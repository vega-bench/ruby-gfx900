#!/usr/bin/env python3
"""Muse Glimmer 1.5 in g9-server with --slots N: every reply byte for byte the one --slots 1 gives, and the tokens a second of N requests at once.

  G9_TSPLIT=0,1 python3 tests/test_glimmer_slots.py build/bin/g9-server MODEL.gguf [--dflash-file DFLASH.gguf] --out DIR [--mode M] [--slots 4]

--mode solo     g9-server --slots 1: every request alone, one after the other; the replies go to DIR/solo.json
--mode slots    g9-server --slots N: the same requests in three waves (greedy ones at once; seeded ones at once; all of them at once, more than
                there are slots, some streamed), beside a client that leaves; to DIR/slots.json
--mode compare  the two files (no server, no card); exit 1 if a reply differs or is missing
--mode reuse    g9-server --slots N with prefix reuse: N chats at once, two turns each; every second turn must go on in its own slot
--mode all      solo, slots, compare (default). A mode a run lets the cards of a bench machine cool in between.

A prompt read behind a reused prefix is cut into other chunks than the whole prompt, and the last bits of the state depend on the cuts, so
solo and slots run with G9_GL_REUSE=0: every prompt is read from its first token on both servers.
The long prompts are a few thousand tokens; with G9_PCHUNK=256 (a ring of 2303 rows) they go past the sliding window's wrap.
"""
import argparse, json, os, subprocess, sys, threading, time, urllib.request


def prompts():
    lines = ["import json", "", ""]
    for i, w in enumerate(["load", "save", "merge", "count"]):
        lines += [f"def {w}_records(path, limit={10 * (i + 1)}):", f'    """{w.capitalize()} the records of a file."""', "    with open(path) as f:",
                  "        rows = [json.loads(x) for x in f]", f"    return rows[:limit] if len(rows) > {i + 3} else rows", "", ""]
    num = "\n".join(f"{i + 1:6d}\t{x}" for i, x in enumerate(lines))
    log = "\n".join(f"{i:04d} {('disk', 'fan', 'link', 'power')[i * 7 % 4]} sensor {i * 37 % 101} reads {i * 7919 % 1000} on node {i * 13 % 17}" for i in range(150))
    return {"chat": "Explain in one paragraph why the sky is blue.",
            "code": "Write a Python function that merges two sorted lists, with a short docstring. Code only.",
            "edit": f"Here is records.py:\n\n{num}\n\nWrite the whole file again without the line numbers, with merge_records renamed to join_records. Code only.",
            "long": f"A log:\n\n{log}\n\nWhich kinds of sensors are there, and on which nodes are the first five lines? Answer briefly."}


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}]


def requests_(n):
    p, r = prompts(), {}
    base = {"max_tokens": n, "reasoning_effort": "none"}
    for k, t in p.items():
        m = {"messages": [{"role": "user", "content": t}], **base}
        r[f"{k}/greedy"] = {**m, "temperature": 0}
        r[f"{k}/seeded"] = {**m, "temperature": 0.8, "seed": 42, "top_k": 40}
    u = lambda t: [{"role": "user", "content": t}]
    r["chat/seeded-all"] = {"messages": u(p["chat"]), **base, "temperature": 0.8, "seed": 7, "top_k": 0}   # full logits on the host
    r["code/stop"] = {"messages": u(p["code"]), **base, "temperature": 0, "stop": ["\n\n", " return"]}
    r["chat/logprobs"] = {"messages": u(p["chat"]), **base, "max_tokens": min(n, 24), "temperature": 0, "logprobs": True, "top_logprobs": 4}
    r["tool/required"] = {"messages": u("What will the weather be in Oslo for the next three days?"), **base, "temperature": 0, "tools": TOOLS, "tool_choice": "required"}
    r["think/budget"] = {"messages": u("How many prime numbers are there below 60?"), "max_tokens": n, "temperature": 0, "reasoning_budget_tokens": 40}
    return r


def post(base, body, stream=False, leave=0):
    q = urllib.request.Request(base + "/v1/chat/completions", json.dumps({**body, "stream": stream}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=900) as f:
        if not stream:
            o = json.load(f); c = o["choices"][0]; m = c["message"]
            calls = [[t["function"]["name"], t["function"]["arguments"]] for t in m.get("tool_calls") or []]
            return {"reply": [m.get("content") or "", m.get("reasoning_content") or "", calls, c["finish_reason"], c.get("logprobs")],
                    "n": o["usage"]["completion_tokens"], "prompt": o["usage"]["prompt_tokens"], "cache_n": o["timings"]["cache_n"], "tps": o["timings"]["predicted_per_second"]}
        text, reason, finish, seen = "", "", None, 0
        for line in f:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            for c in json.loads(line[6:]).get("choices") or []:
                text += c["delta"].get("content") or ""; reason += c["delta"].get("reasoning_content") or ""
                finish = c.get("finish_reason") or finish
            seen += 1
            if leave and seen >= leave: return None   # the connection is closed with the reply half read
        return {"reply": [text, reason, [], finish, None]}


class Server:
    def __init__(self, a, slots, reuse):
        cmd = [a.server, a.model, "--port", str(a.port), "--ctx", str(a.ctx), "--slots", str(slots)]
        if a.dflash_file: cmd += ["--dflash-file", a.dflash_file]
        self.base = f"http://127.0.0.1:{a.port}"
        self.p = subprocess.Popen(cmd, env={**os.environ, "G9_GL_REUSE": "1" if reuse else "0"})
        for _ in range(600):
            if self.p.poll() is not None: sys.exit("the server ended")
            try: urllib.request.urlopen(self.base + "/health", timeout=2); return
            except OSError: time.sleep(0.5)
        self.stop(); sys.exit("the server did not come up")

    def get(self, path): return urllib.request.urlopen(self.base + path, timeout=10).read().decode()

    def stop(self):
        self.p.terminate()
        try: self.p.wait(20)
        except subprocess.TimeoutExpired: self.p.kill()


def at_once(jobs):   # {name: function} -> {name: result}, seconds
    res, t0 = {}, time.time()
    def run(k, f):
        try: res[k] = f()
        except Exception as e: res[k] = {"error": repr(e)}
    th = [threading.Thread(target=run, args=x) for x in jobs.items()]
    for t in th: t.start()
    for t in th: t.join()
    return res, time.time() - t0


def solo(a):
    s, res = Server(a, 1, False), {}
    try:
        for k, b in requests_(a.n).items():
            res[k] = post(s.base, b)
            print(f"  solo {k}: prompt {res[k]['prompt']}, {res[k]['n']} tokens, {res[k]['tps']:.1f} tok/s, {res[k]['reply'][3]}", flush=True)
    finally: s.stop()
    json.dump(res, open(f"{a.out}/solo.json", "w"))
    return 0


def slots(a):
    s, rq, res, bad = Server(a, a.slots, False), requests_(a.n), {}, 0
    waves = {"greedy": [k for k in rq if k.endswith("/greedy")], "seeded": [k for k in rq if k.endswith("/seeded")], "all": list(rq)}
    try:
        for w, names in waves.items():
            jobs = {k: (lambda b=rq[k]: post(s.base, b)) for k in names}
            if w == "all":
                for k in ("chat/greedy", "code/seeded"): jobs[k + "+stream"] = lambda b=rq[k]: post(s.base, b, stream=True)
                jobs["left"] = lambda: post(s.base, rq["chat/greedy"], stream=True, leave=4)
            r, sec = at_once(jobs)
            r.pop("left", None)
            n = sum(x.get("n", 0) for x in r.values())
            print(f"  {w}: {len(r)} replies at once on {a.slots} slots in {sec:.2f} s" + ("" if w == "all" else f": {n} tokens, {n / sec:.1f} tok/s together, prompts included"), flush=True)
            for k, x in r.items(): res[f"{w}:{k}"] = x
        # the decode rate: short prompts, long replies
        b = [{**rq["chat/seeded"], "seed": i, "messages": [{"role": "user", "content": f"Write a long story about a lighthouse, a storm and the number {i}."}], "max_tokens": 200} for i in range(a.slots)]
        for k in sorted({1, 2, a.slots}):
            r, sec = at_once({str(i): (lambda x=b[i]: post(s.base, x)) for i in range(k)})
            n = sum(x.get("n", 0) for x in r.values())
            print(f"  throughput, {k} at once: {n} tokens in {sec:.2f} s, {n / sec:.1f} tok/s together ({', '.join('%.1f' % x.get('tps', 0) for x in r.values())} each)", flush=True)
        for _ in range(50):   # the client that left holds no slot
            st = json.loads(s.get("/slots"))
            if not any(x["is_processing"] for x in st): break
            time.sleep(0.2)
        ok = len(st) == a.slots and not any(x["is_processing"] for x in st) and f"ruby_slots {a.slots}" in s.get("/metrics")
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} /slots: {len(st)} slots, all free again")
    finally: s.stop()
    json.dump(res, open(f"{a.out}/slots.json", "w"))
    return bad


def compare(a):
    x, y, bad = json.load(open(f"{a.out}/solo.json")), json.load(open(f"{a.out}/slots.json")), 0
    want = 2 * sum(k.endswith(("/greedy", "/seeded")) for k in x) + len(x) - sum(k.endswith(("/greedy", "/seeded")) for k in x) + 2
    for k, v in sorted(y.items()):
        ref = x.get(k.split(":")[1].replace("+stream", ""))
        if ref is None or "error" in v: bad += 1; print(f"  FAIL {k}: {v.get('error', 'no solo reply')}"); continue
        same = v["reply"][:2] == ref["reply"][:2] and v["reply"][3] == ref["reply"][3] if k.endswith("+stream") else v["reply"] == ref["reply"] and v["n"] == ref["n"]
        if same: continue
        bad += 1
        p, q = "\n".join(map(str, v["reply"])), "\n".join(map(str, ref["reply"]))
        at = next((i for i, (c, d) in enumerate(zip(p, q)) if c != d), min(len(p), len(q)))
        print(f"  FAIL {k}: differs from --slots 1 at character {at}: {p[at:at + 40]!r} against {q[at:at + 40]!r}")
    if len(y) != want: bad += 1; print(f"  FAIL {len(y)} replies, {want} expected")
    print("FAILED" if bad else "PASSED", f"({bad} of {len(y)} replies differ from --slots 1)")
    return 1 if bad else 0


def reuse(a):
    s, bad, p = Server(a, a.slots, True), 0, list(prompts().values())
    try:
        msgs = [[{"role": "user", "content": f"Chat {i}. " + p[i % 4] + (" Notes: " + " ".join(f"item {i} {j}" for j in range(120)))}] for i in range(a.slots)]
        body = lambda i: {"messages": msgs[i], "max_tokens": 40, "temperature": 0, "reasoning_effort": "none"}
        r, _ = at_once({i: (lambda i=i: post(s.base, body(i))) for i in range(a.slots)})
        for i in range(a.slots): msgs[i] += [{"role": "assistant", "content": r[i]["reply"][0]}, {"role": "user", "content": "Shorter, please."}]
        t, _ = at_once({i: (lambda i=i: post(s.base, body(i))) for i in range(a.slots)})
        for i in range(a.slots):
            ok = "error" not in t[i] and t[i]["cache_n"] >= r[i]["prompt"] - 8
            bad += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} chat {i}: second turn reused {t[i].get('cache_n')} of {t[i].get('prompt')} tokens (first prompt {r[i].get('prompt')})")
    finally: s.stop()
    print("FAILED" if bad else "PASSED")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("server"); ap.add_argument("model"); ap.add_argument("--dflash-file")
    ap.add_argument("--out", required=True); ap.add_argument("--mode", default="all", choices=["all", "solo", "slots", "compare", "reuse"])
    ap.add_argument("--slots", type=int, default=4); ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--port", type=int, default=18233)
    ap.add_argument("-n", type=int, default=96, help="tokens a reply at most")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bad = 0
    for m in ["solo", "slots", "compare"] if a.mode == "all" else [a.mode]:
        print(m, flush=True)
        bad += {"solo": solo, "slots": slots, "compare": compare, "reuse": reuse}[m](a)
    return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())

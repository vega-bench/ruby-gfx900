#!/usr/bin/env python3
"""Muse Glimmer 1.5 in g9-server: prefix reuse, checkpoints past the sliding window, chat resume, against fresh reads.

  test_glimmer_ckpt.py g9-server MODEL.gguf DFLASH.gguf --out DIR [--port P] [--mode state1 | state2 | fresh:NAME | compare | spec:NAME | spec-compare | spec] [--text FILE]

--mode state1, state2: one server with --sys-checkpoint --edit-checkpoint --chat-resume; half of the scenario below; every reply (its text and,
in a second request where the state allows it, the logprobs of its tokens as printed) goes to DIR/state1.json.
--mode fresh:NAME: a new server without checkpoints, that one request only, to DIR/fresh-NAME.json: the reference. A run each,
so that the cards of a bench machine cool in between.
--mode compare: DIR/state1.json and state2.json against every DIR/fresh-*.json; exit 1 if one differs.
--mode spec:NAME: speculation parity, one server as SPECS has it (off: no drafter file; 0, 1, 2: G9_GL_SPEC; fixed: 2 with G9_GL_DFL_ADAPT=0):
short prompts (a chat, code, a numbered file to write back), each greedy, greedy with a stop string, greedy streamed and with --seed 42 at
temperature 0.8 (top_k 40, and all logits), to DIR/spec-NAME.json. No --text.
--mode spec-compare: every DIR/spec-*.json against plain decoding's (spec-0.json): the replies must be the same; exit 1 if one differs or is
missing. --mode spec: all of them one after the other, then the comparison.

state1: a (system prompt S + message, past the window) -> long (a, its reply, another message) -> again (= a: a rewind below
min_rewind(): the checkpoint at its end) -> edit (a with its last words changed: the checkpoint before the end)
state2: a -> newchat (S + another message: the checkpoint where S ends) -> other (another system prompt) -> resume (= a: from the archive).

The prompts are short for the sake of the cards' temperature; run it with G9_PCHUNK=256 (a ring of 2303 rows), so that they still
reach past it. Every restore the scenario is there for is checked too (tokens reused).
"""
import argparse, json, os, subprocess, sys, time, urllib.request


PARTS = {"state1": ["a", "long", "again", "edit"], "state2": ["a", "newchat", "other", "resume"]}


SPECS = {"off": None, "0": {"G9_GL_SPEC": "0"}, "1": {"G9_GL_SPEC": "1"}, "2": {"G9_GL_SPEC": "2", "G9_GL_DFL_ADAPT": "1"},
         "fixed": {"G9_GL_SPEC": "2", "G9_GL_DFL_ADAPT": "0"}}


def spec_prompts():
    lines = ["import json", "", ""]
    for i, w in enumerate(["load", "save", "merge", "count"]):
        lines += [f"def {w}_records(path, limit={10 * (i + 1)}):", f'    """{w.capitalize()} the records of a file."""', "    with open(path) as f:",
                  "        rows = [json.loads(x) for x in f]", f"    return rows[:limit] if len(rows) > {i + 3} else rows", "", ""]
    num = "\n".join(f"{i + 1:6d}\t{x}" for i, x in enumerate(lines))
    return {"chat": "Explain in one paragraph why the sky is blue.",
            "code": "Write a Python function that merges two sorted lists, with a short docstring. Code only.",
            "edit": f"Here is records.py:\n\n{num}\n\nWrite the whole file again without the line numbers, with merge_records renamed to join_records. Code only."}


SPEC_KINDS = {"greedy": {"temperature": 0}, "stop": {"temperature": 0, "stop": ["\n\n", " return"]}, "stream": {"temperature": 0, "stream": True},
              "seeded": {"temperature": 0.8, "seed": 42, "top_k": 40}, "seeded-all": {"temperature": 0.8, "seed": 42, "top_k": 0}}


def spec_run(base, n):
    res = {}
    for name, text in spec_prompts().items():
        for kind, extra in SPEC_KINDS.items():
            b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "reasoning_effort": "none", **extra}
            q = urllib.request.Request(base + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=600) as f:
                if kind == "stream":
                    text_, reason, finish = "", "", None
                    for line in f:
                        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
                        d = json.loads(line[6:])
                        for c in d.get("choices") or []:
                            text_ += c["delta"].get("content") or ""; reason += c["delta"].get("reasoning_content") or ""
                            finish = c.get("finish_reason") or finish
                    r = {"reply": [text_, reason, finish]}
                else:
                    o = json.load(f); c = o["choices"][0]
                    r = {"reply": [c["message"].get("content") or "", c["message"].get("reasoning_content") or "", c["finish_reason"]],
                         "n": o["usage"]["completion_tokens"], "tps": o["timings"]["predicted_per_second"]}
            print(f"  {name} {kind}: {r.get('n', '-')} tokens, {r.get('tps', 0):.1f} tok/s, {r['reply'][2]}", flush=True)
            res[f"{name}/{kind}"] = r
    return res


def spec_compare(out):
    bad, res = 0, {}
    for name in SPECS:
        try: res[name] = json.load(open(f"{out}/spec-{name}.json"))
        except OSError: print(f"  FAIL no {out}/spec-{name}.json"); bad += 1
    for name, x in res.items():
        for k, v in x.items():
            if "0" in res and name != "0" and (v["reply"] != res["0"][k]["reply"] or v.get("n") != res["0"][k].get("n")):
                bad += 1
                a, b = v["reply"][0], res["0"][k]["reply"][0]
                at = next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), min(len(a), len(b)))
                print(f"  FAIL {name} {k}: differs from plain decoding at character {at}: {a[at:at + 40]!r} against {b[at:at + 40]!r}")
        for p in spec_prompts():
            if f"{p}/stream" in x and x[f"{p}/stream"]["reply"] != x[f"{p}/greedy"]["reply"]:
                bad += 1; print(f"  FAIL {name} {p}: the streamed reply is not the whole one")
        tps = [f"{k} {v['tps']:.0f}" for k, v in x.items() if k.endswith(("/greedy", "/seeded"))]
        print(f"  {name:5s} {len(x)} replies; tok/s: {', '.join(tps)}")
    print("FAILED" if bad else "PASSED", f"({bad} differ)")
    return 1 if bad else 0


def scenario(text, reply=""):
    S = "You are a careful technical assistant. Reference notes follow.\n" + text[:2600]
    S2 = "Answer in one sentence. Notes:\n" + text[40000:40600]
    U = "Read this document:\n" + text[4000:9900] + "\n\nWhat is the document about? Name two details."
    r = {
        "a": [("system", S), ("user", U)],
        "edit": [("system", S), ("user", U[:-19] + " Name three details, briefly.")],
        "newchat": [("system", S), ("user", "List the topics of the reference notes. " + text[60000:60800])],
        "other": [("system", S2), ("user", "Summarise: " + text[70000:71500])],
    }
    r["long"] = r["a"] + [("assistant", reply), ("user", "And this one:\n" + text[20000:21500] + "\n\nCompare both.")]
    r["again"] = r["resume"] = r["a"]
    return {k: [{"role": a, "content": c} for a, c in v] for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("server"); ap.add_argument("model"); ap.add_argument("dflash")
    ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=18231)
    ap.add_argument("--mode", default="state1"); ap.add_argument("--text"); ap.add_argument("-n", type=int, default=0, help="tokens a reply (12; spec: 160)")
    a = ap.parse_args()
    if a.mode == "spec-compare": return spec_compare(a.out)
    if a.mode == "spec":
        for name in SPECS:
            print(f"spec {name}", flush=True)
            if subprocess.call([sys.executable, os.path.abspath(__file__)] + [f"spec:{name}" if x == "spec" else f"--mode=spec:{name}" if x == "--mode=spec" else x
                                                                            for x in sys.argv[1:]]): return 1
        return spec_compare(a.out)
    spec = a.mode.split(":")[1] if a.mode.startswith("spec:") else None
    if spec is not None and spec not in SPECS: ap.error(f"--mode spec: one of {', '.join(SPECS)}")
    if a.mode == "compare":
        st, bad = {}, 0
        for m in PARTS: st.update({k: v for k, v in json.load(open(f"{a.out}/{m}.json")).items() if k not in st})
        for f in sorted(os.listdir(a.out)):
            if not f.startswith("fresh-"): continue
            name, fr = f[6:-5], json.load(open(f"{a.out}/{f}"))
            for k in [name] + {"a": ["again", "resume"]}.get(name, []):
                for kind in ("logprobs", "greedy", "seeded"):
                    if kind not in fr or kind not in st[k]: continue
                    x, y = st[k][kind], fr[kind]
                    same = x["reply"] == y["reply"]
                    bad += not same
                    print(f"  {'ok  ' if same else 'FAIL'} {k:8s} {kind:8s} = fresh read of {name}: {x['n']} tokens; reused {x['cache_n']} of {x['prompt']}, "
                          f"prompt {x['prompt_ms']:.0f} ms against {y['prompt_ms']:.0f} ms fresh")
        for k in ("again", "edit", "newchat", "resume"):
            ok = st[k]["logprobs"]["cache_n"] > 0
            bad += not ok
            print(f"  {'ok  ' if ok else 'FAIL'} {k}: {st[k]['logprobs']['cache_n']} tokens not read again")
        print("FAILED" if bad else "PASSED", f"({bad} differ)")
        return 1 if bad else 0
    base = f"http://127.0.0.1:{a.port}"
    args = [a.server, a.model, "--dflash-file", a.dflash, "--port", str(a.port), "--ctx", "16384"]
    env = dict(os.environ)
    if spec is not None:
        if SPECS[spec] is None: args = [a.server, a.model, "--port", str(a.port), "--ctx", "16384"]
        else: env.update(SPECS[spec])
    elif a.mode in PARTS: args += ["--sys-checkpoint", "--edit-checkpoint", "--chat-resume", "6000"]
    else: args += ["--sys-checkpoint", "--edit-checkpoint"]   # the same cuts, so the same chunks: nothing to restore in a first request
    p = subprocess.Popen(args, env=env)
    try:
        for _ in range(240):
            if p.poll() is not None: print("the server ended"); return 1
            try: urllib.request.urlopen(base + "/health", timeout=2); break
            except OSError: time.sleep(0.5)

        def ask(msgs, kind):
            b = {"messages": msgs, "max_tokens": a.n or 12, "temperature": 0}
            if kind == "logprobs": b.update(logprobs=True, top_logprobs=4)
            if kind == "seeded": b.update(temperature=0.8, seed=11, top_k=40)
            t0 = time.time()
            r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
            c, t = r["choices"][0], r["timings"]
            print(f"  {kind}: reused {t['cache_n']} of {r['usage']['prompt_tokens']}, prompt {t['prompt_ms']:.0f} ms, {time.time() - t0:.2f} s", flush=True)
            return {"reply": [c["message"], c.get("logprobs")], "n": r["usage"]["completion_tokens"], "cache_n": t["cache_n"],
                    "prompt": r["usage"]["prompt_tokens"], "prompt_ms": t["prompt_ms"]}

        if spec is not None:
            os.makedirs(a.out, exist_ok=True)
            json.dump(spec_run(base, a.n or 160), open(f"{a.out}/spec-{spec}.json", "w"))
            return 0
        text, res = open(a.text, encoding="utf-8", errors="replace").read(), {}
        os.makedirs(a.out, exist_ok=True)
        if a.mode in PARTS:
            sc = scenario(text)
            for name in PARTS[a.mode]:
                print(name, flush=True)
                res[name] = {"logprobs": ask(sc[name], "logprobs")}
                if name == "a": sc = scenario(text, res["a"]["logprobs"]["reply"][0].get("content") or "It is about a program.")
                if name == "again":   # the state is at the prompt's end again: drafts on, greedy and seeded
                    res[name]["greedy"] = ask(sc[name], "greedy")
                    res[name]["seeded"] = ask(sc[name], "seeded")
            json.dump(res, open(f"{a.out}/{a.mode}.json", "w"))
        else:
            name = a.mode.split(":")[1]
            res = {k: ask(scenario(text)[name], k) for k in (["logprobs"] if name != "a" else ["logprobs", "greedy", "seeded"])}
            json.dump(res, open(f"{a.out}/fresh-{name}.json", "w"))
    finally:
        p.terminate()
        try: p.wait(20)
        except subprocess.TimeoutExpired: p.kill()
    return 0


if __name__ == "__main__": sys.exit(main())

#!/usr/bin/env python3
"""Agent workload on g9-server slots: a long chat that writes while a subagent works through short tool turns.

  bench/agent_slots.py URL --doc DIR [--main 90000] [--sub 14000] [--turns 12] [--samp] [--json F]

Main: one prompt of --main tokens, then a long reply, streamed. Subagent: a prompt of --sub tokens, then --turns turns; each
adds a 1-4K token "tool result" and writes 30-120 tokens. Phases on one server (2 or more slots), in this order:
  shared   the main chat writes while the subagent works
  solo     the main chat alone, then the subagent alone (same requests)
Reported for shared: the main chat's tok/s over the whole window (from the subagent's first turn to its last token), the
subagent's tok/s (its tokens / the same window, reading included), the total, and the main chat's tok/s and longest pause
while the subagent's first prompt is read. Every reply must equal its solo one (exit 1 if not). Tokens are counted with
/tokenize. DIR: text files to read from (sources, docs), in sorted order."""
import argparse, glob, hashlib, json, os, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("--doc", required=True); ap.add_argument("--main", type=int, default=90000)
ap.add_argument("--sub", type=int, default=14000); ap.add_argument("--turns", type=int, default=12)
ap.add_argument("--subs", type=int, default=1, help="subagents at once, each with its own text (slots >= subs + 1)")
ap.add_argument("--samp", action="store_true", help="temperature 0.7 with fixed seeds (default: greedy)")
ap.add_argument("--main-max", type=int, default=12000); ap.add_argument("--no-solo", action="store_true"); ap.add_argument("--json")
a = ap.parse_args()
def post(path, body, timeout=3600):
    return urllib.request.urlopen(urllib.request.Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout)
def toks(s): return json.load(post("/tokenize", {"content": s}))["tokens"]
def text(t): return json.load(post("/detokenize", {"tokens": t}))["content"]
READ = [1000, 2000, 4000, 1500, 3000, 1200]; WRITE = [40, 80, 120, 60, 30, 100]
need = a.main + a.subs * (a.sub + sum(READ[i % 6] for i in range(a.turns))) + 2000
src = ""
for f in sorted(glob.glob(os.path.join(a.doc, "**", "*"), recursive=True)):
    if os.path.isfile(f) and f.endswith((".cpp", ".h", ".md", ".txt", ".py", ".c")): src += "// file " + os.path.basename(f) + "\n" + open(f, errors="replace").read()
    if len(src) > need * 6: break
doc = toks(src)
if len(doc) < need: sys.exit("not enough text in --doc")
at = 0
def cut(n):
    global at
    s = text(doc[at:at + n]).replace("�", ""); at += n
    return s
MAIN = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": cut(a.main) +
        "\n\nWrite a very long and detailed design document for the code above: every file, every function, in many sections."}]
TEXT = [(cut(a.sub), [cut(READ[i % 6]) for i in range(a.turns)]) for _ in range(a.subs)]
class Run:   # one streamed request: text pieces with their arrival times
    def __init__(s, msgs, n, seed): s.msgs, s.n, s.seed, s.ev, s.stop, s.t0, s.err, s.done = msgs, n, seed, [], False, time.time(), None, False
    def go(s):
        try:
            b = {"model": "m", "messages": s.msgs, "max_tokens": s.n, "ignore_eos": True, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
            b.update({"temperature": 0.7, "seed": s.seed} if a.samp else {"temperature": 0})
            with post("/v1/chat/completions", b) as r:
                for l in r:
                    if s.stop: return s
                    l = l.decode().strip()
                    if l == "data: [DONE]": s.done = True
                    if not l.startswith("data:") or s.done: continue
                    j = json.loads(l[5:])
                    if "error" in j: raise RuntimeError(j["error"])
                    c = (j.get("choices") or [{}])[0].get("delta", {}).get("content")
                    if c: s.ev.append((time.time(), c))
            if not s.done and not s.stop: raise RuntimeError("the stream ended early")
        except Exception as e: s.err = repr(e)
        return s
    def text(s): return "".join(c for _, c in s.ev)
    def count(s, t0, t1): x = "".join(c for t, c in s.ev if t0 < t <= t1); return len(toks(x)) if x else 0
def sub_one(k):
    SUB0, RES = TEXT[k]
    m = [{"role": "system", "content": "You are a subagent. Read what the tools return and answer briefly."}, {"role": "user", "content": SUB0 + "\n\nWhat should be read next?"}]
    out = []
    for i in range(a.turns + 1):
        r = Run(m, WRITE[i % 6], 500 + i).go(); out.append(r)
        if r.err: break
        if i < a.turns: m = m + [{"role": "assistant", "content": r.text()}, {"role": "user", "content": "Tool result:\n" + RES[i] + "\n\nContinue."}]
    return out
def sub(at_once=True):   # every subagent's runs, first prompts first
    o = [None] * a.subs
    if at_once:
        def go(k): o[k] = sub_one(k)
        th = [threading.Thread(target=go, args=(k,)) for k in range(a.subs)]
        for x in th: x.start()
        for x in th: x.join()
    else: o = [sub_one(k) for k in range(a.subs)]
    if any(len(x) < a.turns + 1 or x[-1].err for x in o): print("ERROR", [x[-1].err for x in o]); sys.exit(1)
    return [x[i] for i in range(a.turns + 1) for x in o]
def main_bg(n):
    r = Run(MAIN, n, 7); th = threading.Thread(target=r.go, daemon=True); th.start()
    while len(r.ev) < 20 and th.is_alive(): time.sleep(0.01)
    return r, th
res = {}
m, th = main_bg(a.main_max)
t0 = time.time(); S = sub(); tend = time.time(); alive = th.is_alive()
m.stop = True; th.join(60)
if m.err: print("ERROR", m.err); sys.exit(1)
K = a.subs; tr = min(x.t0 for x in S[K:2 * K])                                # the subagent's first tool turn
tw = min(tend, m.ev[-1][0]) if not alive else tend
w = tend - tr; first = min(x.ev[0][0] for x in S[:K])
mt = m.count(tr, tend); st = sum(len(toks(x.text())) for x in S[K:])
gaps = [b[0] - x[0] for x, b in zip(m.ev, m.ev[1:]) if b[0] > t0]
res = {"main_tps": mt / w, "sub_tps": st / w, "total_tps": (mt + st) / w, "window_s": w, "main_tokens": mt, "sub_tokens": st,
       "main_tps_first_read": m.count(t0, first) / (first - t0), "first_read_s": first - t0, "main_longest_pause_s": max(gaps),
       "sub_turn_s": w / a.turns, "main_lasted": alive}
print("shared: main %.1f tok/s, subagent %.1f tok/s, total %.1f tok/s (%d turns in %.1f s: %.2f s a turn); first prompt: read in %.1f s, main %.1f tok/s; longest pause of main %.2f s%s" % (
    res["main_tps"], res["sub_tps"], res["total_tps"], a.turns, w, w / a.turns, first - t0, res["main_tps_first_read"], max(gaps), "" if alive else "  (MAIN ENDED EARLY)"), flush=True)
bad = 0
if not a.no_solo:
    n = min(a.main_max, len(toks(m.text())) + 8)
    q, th = main_bg(n); th.join()
    if q.err or len(q.ev) < 2: print("ERROR solo main:", q.err or "no text"); sys.exit(1)
    # the shared reply is cut off when the subagents finish; the solo one is complete, so it must hold all of it
    x, y = m.text(), q.text(); k = min(len(x), len(y)); ok = bool(x) and y.startswith(x); bad += not ok
    i = next((i for i in range(k) if x[i] != y[i]), k)
    d = q.ev[-1][0] - q.ev[0][0]
    res["main_solo_tps"] = q.count(q.ev[0][0], q.ev[-1][0]) / d
    Q = sub(False); d = sum(u.ev[-1][0] - u.t0 for u in Q[K:]) / K
    same = [u.text() == v.text() for u, v in zip(S, Q)]; bad += same.count(False)
    res["sub_solo_turn_s"] = d / a.turns
    res["md5_solo_main"] = hashlib.md5(y[:2000].encode()).hexdigest(); res["md5_solo_sub"] = [hashlib.md5(v.text().encode()).hexdigest()[:8] for v in Q]
    res["txt_solo_sub"] = [v.text() for v in Q]; res["txt_sub"] = [v.text() for v in S]; res["txt_solo_main"] = y[:4000]
    print("solo md5: main[:2000] %s, subagent %s" % (res["md5_solo_main"][:8], " ".join(res["md5_solo_sub"])))
    print("solo: main %.1f tok/s, subagent %.2f s a turn; main %s (%d characters%s), subagent %d of %d replies equal" % (res["main_solo_tps"], d / a.turns,
          "equal" if ok else "DIFFERENT", k, "" if ok else ", first difference at %d" % i, sum(same), len(same)))
res["md5_main"] = hashlib.md5(m.text()[:4000].encode()).hexdigest(); res["md5_sub"] = hashlib.md5("|".join(x.text() for x in S).encode()).hexdigest()
res["different"] = bad
print("md5 main[:4000] %s sub %s" % (res["md5_main"][:12], res["md5_sub"][:12]))
print("AGENT", "FAIL" if bad else "PASS")
if a.json: json.dump(res, open(a.json, "a")); open(a.json, "a").write("\n")
sys.exit(1 if bad else 0)

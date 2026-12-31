#!/usr/bin/env python3
"""tests/engine_match.py: does a plugged-in engine give Ruby's own replies? (docs/engine-slot.md; one card is enough, a server after the other)
  engine_match.py record URL OUT.json [--key K]     a server started with --engine off, then one with --engine NAME, all else the same
  engine_match.py compare RUBY.json ENGINE.json     exit 0: the engine may be on by default as far as its replies go
The limits are Ruby's for a change that is not bit for bit: greedy text the same for 128 tokens, KLD at most 1e-4 and the same first
choice in 99.9 % of the places. KLD here is over the 20 likeliest tokens, up to where the two texts part."""
import argparse, json, math, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENS, SAME, KLD, TOP1 = 256, 128, 1e-4, 0.999


def prompts():
    api, faq = ((ROOT / "docs" / f).read_text("utf-8") for f in ("api.md", "faq.md"))
    return {"story": "Write the opening of a novel about a lighthouse keeper who finds a letter addressed to them, dated tomorrow.",
            "letter": "Write a polite letter to a landlord about a heating system that has failed twice this winter.",
            "explain": "Explain to a curious twelve-year-old why the sky is blue and sunsets are red.",
            "essay": "Argue for and against a four-day working week, then say which side is stronger.",
            "python": "Write a Python function that merges overlapping intervals, with type hints, a docstring and five tests.",
            "c": "Write a thread-safe ring buffer in C++17 with push, try_pop and size, and explain the memory order you use.",
            "json": "List eight countries as a JSON array of objects with name, capital, population and currency. JSON only.",
            "maths": "A tank fills in 6 hours with pipe A and 9 hours with pipe B; a leak empties it in 18. How long with all three open? Show the steps.",
            "edit": "Return this text with every heading in capitals and nothing else changed:\n\n" + faq[:3000],
            "2K read": api[:8000] + "\n\nSummarise this in five points.", "6K read": api[:12000] + faq[:12000] + "\n\nWhat would a new user get wrong first?",
            "table": "Make a Markdown table comparing five sorting algorithms by best, average and worst case, memory and stability."}


def record(a):
    out = {}
    def ask(**kw):
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + a.key} if a.key else {})}
        b = {"model": "m", "max_tokens": TOKENS, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **kw}
        return json.load(urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(b).encode(), h), timeout=900))
    for name, p in prompts().items():
        m, t0 = [{"role": "user", "content": p}], time.time()
        plain, lp, seed = ask(messages=m), ask(messages=m, logprobs=True, top_logprobs=20), ask(messages=m, temperature=0.8, seed=7, top_k=40)
        text = lambda r: r["choices"][0]["message"].get("content") or ""
        out[name] = {"greedy": text(plain), "seeded": text(seed), "n": plain["usage"]["completion_tokens"], "tok_s": plain["timings"].get("predicted_per_second"),
                     "lp": [[x["token"], [[t["token"], t["logprob"]] for t in x["top_logprobs"]]] for x in lp["choices"][0]["logprobs"]["content"]]}
        print(f"{name}: {out[name]['n']} tokens, {time.time() - t0:.1f} s", flush=True)
    json.dump(out, open(a.out, "w"))


def compare(a):
    x, y = (json.load(open(f)) for f in (a.ruby, a.engine))
    bad, ks, first, places = [], [], 0, 0
    if set(x) != set(y) or set(x) != set(prompts()): sys.exit("the two files do not hold the same prompts")
    for name in x:
        p, q = x[name], y[name]
        n = 0
        for u, v in zip(p["lp"], q["lp"]):
            P, Q = dict(u[1]), dict(v[1])
            low = min(Q.values(), default=-20.0)
            ks.append(max(0.0, sum(math.exp(l) * (l - Q.get(t, low)) for t, l in P.items())))
            first += u[1][0][0] == v[1][0][0]; places += 1
            if u[0] != v[0]: break
            n += 1
        same = p["lp"] and n == len(p["lp"]) == len(q["lp"])
        # without logprobs the drafts are on: the engine's own text must not change with them
        if q["greedy"] != "".join(t for t, _ in q["lp"]) and p["greedy"] == "".join(t for t, _ in p["lp"]): bad.append(f"{name}: the engine's text changes with drafts")
        if not same and n < SAME: bad.append(f"{name}: the same for {n} tokens only (limit {SAME})")
        print(f"{name:9} greedy {'the same, ' + str(n) if same else 'the same for ' + str(n)} tokens, seeded {'the same' if p['seeded'] == q['seeded'] else 'another text'}, "
              f"{p['tok_s'] or 0:.0f} -> {q['tok_s'] or 0:.0f} tok/s")
    k, t = sum(ks) / max(1, len(ks)), first / max(1, places)
    if k > KLD: bad.append(f"KLD {k:.2e} (limit {KLD:.0e})")
    if t < TOP1: bad.append(f"the same first choice in {100 * t:.2f} % of the places (limit {100 * TOP1:.1f})")
    print(f"KLD {k:.2e}, the same first choice in {100 * t:.2f} % of {places} places; speeds are single runs, not a comparison")
    for b in bad: print("FAIL", b)
    print("FAILED" if bad else "PASSED")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest="do", required=True)
    r = s.add_parser("record"); r.add_argument("url"); r.add_argument("out"); r.add_argument("--key", default="")
    c = s.add_parser("compare"); c.add_argument("ruby"); c.add_argument("engine")
    a = ap.parse_args(); sys.exit(record(a) if a.do == "record" else compare(a))

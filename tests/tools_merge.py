# tools_merge.py CHECK CUR.json[,CUR2.json ...] PREV (a count, or PREV.json[,PREV2.json ...]): adds up the parts of one tools.py run
# (tools.py --part) and judges the whole: exactly the requests tools.py makes, each once, and no more failures than the previous release.
import collections, json, os, subprocess, sys
c, cur, prev = sys.argv[1:4]
K = lambda r: (r["kind"], r["case"], r["temp"], r["seed"], r["think"], r["stream"])
def load(a): return [r for f in a.split(",") for r in json.load(open(f))]
def expected():   # from tools.py itself, so the list cannot fall behind its cases
    t = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools.py")
    return {tuple(k) for k in json.loads(subprocess.run([sys.executable, "-I", t, "0", os.devnull, "--list"], capture_output=True, text=True, check=True).stdout)}
try:
    A = load(cur); fp = int(prev) if prev.isdigit() else sum(bool(r["probs"]) for r in load(prev))
    want = expected(); got = collections.Counter(K(r) for r in A if r["kind"] != "same")   # a "same" row is a note on two requests, not a request
    miss, extra, twice = sorted(want - set(got)), sorted(set(got) - want), sorted(k for k, n in got.items() if n > 1)
    fa = sum(bool(r["probs"]) for r in A)
    ok = not (miss or extra or twice) and fa <= fp
    bad = "".join("; %d %s: %s" % (len(l), n, " ".join(map(str, l[0]))) for n, l in (("missing", miss), ("unknown", extra), ("run twice", twice)) if l)
    print("%s %s %d of %d requests in %d parts, %d failed (the previous release: %d)%s" % ("PASS" if ok else "FAIL", c, len(got), len(want), cur.count(",") + 1, fa, fp, bad))
except Exception as e: print("FAIL %s no result: %s" % (c, e))

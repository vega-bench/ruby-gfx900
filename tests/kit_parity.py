#!/usr/bin/env python3
"""Compare scripts/ruby_kit/fit.py with the engine's own fit check on real files (CPU only, nothing is loaded).

  tests/kit_parity.py FILE.gguf ... --info "docker run --rm --entrypoint g9-info -v /models:/models:ro IMAGE"

One "PASS|FAIL NAME DETAIL" line a figure set g9-info --fit prints (Qwen and Glimmer models, one card, one slot)."""
import argparse
import concurrent.futures
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from ruby_kit import fit, gguf, planner  # noqa: E402

FREE = float(os.environ.get("FIT_FREE_GB", 16.98))


def one(info, path):
    out, name = [], os.path.basename(path)
    r = subprocess.run(info + [path, "--fit", str(FREE)], capture_output=True, text=True, timeout=300)
    said = r.stderr.strip()[-160:]
    try:
        L = planner.Loaded(path)
        m, c, head = L.m, L.c, L.head
    except planner.KitError as e:
        return [("PASS" if r.returncode else "FAIL", name, "%s | %s" % (e, said))]
    if L.kind != "chat" or c is None or L.problems and r.returncode:
        return [("PASS" if r.returncode else "FAIL", name, "%s | %s" % ("; ".join(L.problems) or L.what, said))]
    if r.returncode and "unsupported architecture" in said:
        return [("SKIP", name, "this g9-info is older than %s" % m.arch)]
    rows = re.findall(r"^    (f16 |q8_0) KV, MTP (on |off): weights ([\d.]+) GB \+ buffers ([\d.]+) GB \+ KV ([\d.]+) KiB a token: most that fits --ctx (\d+)", r.stdout, re.M)
    rows += [("f16", "off", *x) for x in re.findall(r"one card,\s+0 taps: weights ([\d.]+) GB \+ buffers ([\d.]+) GB \+ KV ([\d.]+) KiB a token: most that fits --ctx (\d+)", r.stdout)]
    for lm in ("0", "1") if c.family == "glimmer" else ():    # both cards of the tensor split, the head whole or cut
        env = dict(os.environ, G9_GL_TS_LM=lm)
        cmd = [x for i in info for x in ([i, "-e", "G9_GL_TS_LM=" + lm] if i == "run" else [i])]
        said2 = subprocess.run(cmd + [path, "--fit", str(FREE)], capture_output=True, text=True, timeout=300, env=env).stdout
        lines = re.findall(r"G9_TSPLIT rank (\d)[^:]*?\s0 taps: weights ([\d.]+) GB \+ buffers ([\d.]+) GB \+ KV ([\d.]+) KiB a token: most that fits --ctx (\d+)", said2)
        for rank, *want in lines:
            p = fit._glimmer_plan(m, c, False, 1, int(rank), lm == "1" and "output.weight" in m.by_name)
            got = ["%.2f" % (p.weights / 1e9), "%.2f" % (p.buffers() / 1e9), "%.1f" % p.kib(), str(min(p.max_ctx(int(FREE * 1e9)), c.n_ctx_train))]
            out.append(("PASS" if got == want else "FAIL", "%s tensor split rank %s lm %s" % (name, rank, lm), "ours %s, engine %s" % (got, want)))
        if not lines:
            out.append(("FAIL", name, "g9-info printed no tensor split figures"))
    if not rows:
        return [("SKIP" if r.returncode == 0 else "FAIL", name, "g9-info has no fit figures for %s: %s" % (m.arch, said))]
    for kv, mtp, *want in rows:
        p = fit.plan(m, c, kv.strip(), 1, mtp.strip() == "on", head)
        got = ["%.2f" % (p.weights / 1e9), "%.2f" % (p.buffers() / 1e9), "%.1f" % p.kib(), str(min(p.max_ctx(int(FREE * 1e9)), c.n_ctx_train if c.family in ("glimmer", "cascade", "chonk", "gemma4") else 1 << 30))]
        out.append(("PASS" if got == want else "FAIL", "%s %s mtp %s" % (name, kv.strip(), mtp.strip()), "ours %s, engine %s" % (got, want)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--info", default="g9-info")
    a = ap.parse_args()
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        for rows in ex.map(lambda p: one(shlex.split(a.info), p), a.files):
            for st, n, d in rows:
                bad += st == "FAIL"
                print(st, n, d)
    sys.exit(bad > 0)

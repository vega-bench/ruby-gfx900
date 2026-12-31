#!/usr/bin/env python3
"""spec_observe.py --quant q4|q5 --tree DIR [--depth 1,2,3,4] [--env K=V] [--dry-run]: what every MTP cycle did with its drafts.

For each prompt and draft depth: cycles, tokens drafted, accepted, rejected and emitted, and how many cycles accepted 0, 1, 2 .. drafts,
as counted by g9-gen. The text must be plain decoding's, and the counts must add up. No speed is reported: it only shows where
drafts are lost, which is what a wider verify or another draft head would have to win back. One card, through gpuq."""
import argparse, re, sys
import card
from qualify import CODE, COMMON

PROMPTS = {"code": CODE, "prose": "Describe, in three paragraphs, how a harbour town wakes up on a winter morning.",
           "rewrite": "Repeat this function with every variable renamed to a longer, clearer name. Code only.\n\ndef f(a, b):\n    c = []\n    for d in a:\n        if d not in b:\n            c.append(d)\n    return sorted(c)",
           "json": "Give a JSON array of ten planets and moons with name, radius_km and parent. JSON only.",
           "maths": "What is 37 * 46? Show each step on its own line."}
LINE = re.compile(r"mtp depth (\d+): (\d+) cycles, ([\d.]+) drafts accepted a cycle .*?histogram:((?: \d+)+)")
TOKENS = re.compile(r"decode (\d+) tokens")


def observe(log, depth):
    """the counts of one run, or what is wrong"""
    m, t = LINE.search(log), TOKENS.search(log)
    if not m or not t:
        return None, "no MTP counts in the log"
    cycles, hist = int(m[2]), [int(x) for x in m[4].split()]
    while len(hist) > depth + 1 and not hist[-1]:
        hist.pop()
    accepted = sum(i * n for i, n in enumerate(hist))
    r = dict(cycles=cycles, drafted=cycles * depth, accepted=accepted, rejected=cycles * depth - accepted, emitted=accepted + cycles, tokens=int(t[1]), histogram=hist)
    if int(m[1]) != depth or not cycles:
        return r, "asked for depth %d, ran %s, %d cycles" % (depth, m[1], cycles)
    if len(hist) > depth + 1 or sum(hist) != cycles or abs(accepted / cycles - float(m[3])) > 0.006:
        return r, "the counts do not add up"
    if not 0 <= r["emitted"] - r["tokens"] <= depth + 1 and not 0 <= r["tokens"] - r["emitted"] <= 1:
        return r, "%d tokens emitted by the cycles, %d in the reply" % (r["emitted"], r["tokens"])       # the last cycle may be cut short
    return r, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", choices=("q4", "q5"), required=True)
    ap.add_argument("--depth", default="1,2,3,4")
    ap.add_argument("-n", type=int, default=384, help="tokens a reply")
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    card.add_args(ap)
    a = ap.parse_args()
    depths = [int(x) for x in a.depth.split(",")]
    env = {**COMMON, **dict(x.split("=", 1) for x in a.env)}
    build = card.Build(a, ["g9-gen"])
    print("%s, depths %s, %d prompts, %s\n%s" % (a.quant, a.depth, len(PROMPTS), env, build.identity()))
    if a.dry_run:
        return 0
    card.one_card(a)
    if not a.fake:
        card.pinned(card.MODEL[a.quant], card.HEAD)
    out = card.new_out("spec-%s" % a.quant)
    bad, notes, rows = [], [], []
    try:
        for name, prompt in PROMPTS.items():
            plain = None
            for d in [0] + depths:
                rc, text, log, _ = build.run("g9-gen", [card.MODEL[a.quant], "-p", prompt, "--temp", "0", "--ctx", "8192", "-n", a.n, "--mtp", d, "--mtp-gap", "0", "--mtp-file", card.HEAD],
                                             env, out, "%s-d%d" % (name, d), 400)
                text = "\n".join(x for x in text.splitlines() if "tok/s" not in x).strip()
                if rc or not text:
                    bad.append("%s depth %d: exit %d, %d characters" % (name, d, rc, len(text)))
                    continue
                if d == 0:
                    plain = text
                    continue
                if plain is not None and text != plain:
                    bad.append("%s depth %d: the text differs from plain decoding" % (name, d))
                r, why = observe(log, d)
                if why:
                    bad.append("%s depth %d: %s" % (name, d, why))
                if r:
                    rows.append(dict(prompt=name, depth=d, **r))
                    notes.append("%-8s depth %d: %4d cycles, %5d drafted, %5d accepted, %5d rejected, %5d emitted; cycles by accepted drafts %s" % (
                        name, d, r["cycles"], r["drafted"], r["accepted"], r["rejected"], r["emitted"], r["histogram"]))
    except card.Stall as e:
        bad.append(str(e))
    return card.finish(out, bad, [], notes, {"quant": a.quant, "env": env, "build": build.identity(), "rows": rows})


if __name__ == "__main__":
    sys.exit(main())

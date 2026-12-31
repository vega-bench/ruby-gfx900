#!/usr/bin/env python3
"""launch_args_safety.py --quant q4|q5 --tree DIR --lib libruby-launch-args.so [--rounds 40] [--dry-run]: is launch_args safe on a card?

launch_args keeps launch arguments in card memory (src/exec/args); a mistake shows up as wrong text, a hang
or growing memory, so that is what this looks for. Everything is compared with the same build without the library.
  same      check-n with all logits hashed and 256 tokens, plain and with MTP 4, decode graphs on and off (graph replay)
  wrap      a server with two chats at once for --rounds rounds: the texts stay the same, the packet queue goes round at least 8 times
  memory    the card's and the process's memory between a quarter of those rounds and the end: at most 32 MB more
  teardown  five short runs one after another: each ends with exit 0, nothing in the log
  cards     two cards at once, only when the job has both: each keeps its own store
More than half of the launches must have used card memory, or nothing was tested. No speed is reported. Through gpuq."""
import argparse, os, re, subprocess, sys, time
from pathlib import Path
import card
from qualify import CODE, COMMON, HASH, REPLIES, two_slots

QUEUE = 16384       # packets in a HIP queue
REPORT = re.compile(r"launch_args: (\d+) launches, (\d+) with arguments in card memory; (\d+) blocks, (\d+) KB kept; (\d+) were in card memory already, (\d+) unknown")
GROWTH = 32


def rss_mb(s):
    if s.build.fake:
        return 0
    pid = subprocess.run(["docker", "inspect", "-f", "{{.State.Pid}}", s.name], capture_output=True, text=True, timeout=10).stdout.strip()
    m = re.search(r"VmRSS:\s+(\d+) kB", Path("/proc/%s/status" % pid).read_text())
    return int(m[1]) >> 10


def used(log, bad, what):
    """the library's own count; 0 when it did nothing"""
    m = max(REPORT.finditer(log), key=lambda x: int(x[1]), default=None)     # it reports as it goes, the server is not ended cleanly
    if not m or int(m[2]) * 2 <= int(m[1]) or "arguments stay in host memory" in log:
        bad.append("%s: %s" % (what, m[0] if m else "the library reported nothing"))
        return 0
    return int(m[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", choices=("q4", "q5"), required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=40)
    card.add_args(ap)
    a = ap.parse_args()
    build = card.Build(a, ["g9-gen", "g9-server"])
    if not a.lib.is_file():
        sys.exit("missing: %s" % a.lib)
    lib, model = a.lib.resolve(), card.MODEL[a.quant]
    ident = {**build.identity(), "lib": str(lib), "lib_sha256": card.sha256(lib)}
    two = "," in os.environ.get("ROCR_VISIBLE_DEVICES", "") or bool(a.fake)
    print("%s, %d rounds, cards part: %s\n%s" % (a.quant, a.rounds, "yes" if two else "no (needs a two-card job)", ident))
    if a.dry_run:
        return 0
    if not a.fake and not os.environ.get("GPUQ_JOB"):
        sys.exit("run it through gpuq")
    if not a.fake:
        card.pinned(model, card.HEAD)
    out = card.new_out("launch-args-%s" % a.quant)
    bad, open_, notes = [], [], []
    ON = {"G9_LAUNCH_ARGS": 2}

    def gen(label, on, args, env):
        rc, text, log, _ = build.run("g9-gen", [model, "-p", CODE, "--temp", "0", "--ctx", "8192", "--mtp-file", card.HEAD, *args],
                                     {**COMMON, **env, **(ON if on else {})}, out, label, 500, preload=[lib] if on else [])
        text = "\n".join(x for x in text.splitlines() if "tok/s" not in x)
        if rc or not text.strip() or card.BAD_LOG.search(log):
            bad.append("%s: exit %d, %s" % (label, rc, (card.BAD_LOG.search(log) or ["no error in the log"])[0]))
        if on:
            used(log, bad, label)
        return text

    try:
        for graph in (1, 0):
            for name, args, env in (("check-n", ["--check-n", "--mtp", 0], {"G9_LOGIT_HASH": 1}), ("mtp0", ["-n", 256, "--mtp", 0], {}), ("mtp4", ["-n", 256, "--mtp", 4], {})):
                x, y = (gen("%s-graph%d-%s" % (name, graph, "on" if on else "off"), on, args, {**env, "G9_GRAPH": graph}) for on in (False, True))
                if name == "check-n" and not (HASH.search(x) and "PASS" in x):
                    bad.append("check-n graph %d: no hash or no PASS without the library" % graph)
                if x != y:
                    bad.append("%s graph %d: the result differs with the library" % (name, graph))
        notes.append("same: check-n, plain and MTP 4 text, graphs on and off")
        for i in range(5):
            gen("teardown-%d" % i, True, ["-n", 8, "--mtp", 4], {})
        notes.append("teardown: 5 short runs")

        pair, want = REPLIES[:2], None
        args = ["--ctx", 16384, "--slots", 2, "--mtp", 4, "--mtp-file", card.HEAD, "--alias", "card"]
        for on in (False, True):
            label = "wrap-" + ("on" if on else "off")
            with card.Server(build, out, label, model, args, {**COMMON, **(ON if on else {})}, observe=False, preload=[lib] if on else []) as s:
                alone = [card.said(s.chat(p[1], p[2])) for p in pair]
                want = want or alone
                base, overlap = None, False
                for i in range(a.rounds if on else 2):
                    got, both = two_slots(s, pair)
                    overlap |= both
                    if [card.said(x) for x in got] != want or alone != want:
                        bad.append("%s round %d: the text changed" % (label, i))
                        break
                    if i == a.rounds // 4:
                        base = card.vram_mb(), rss_mb(s)
                if not overlap:
                    bad.append(label + ": the two chats never decoded together")
                if on and base:
                    end = card.vram_mb(), rss_mb(s)
                    notes.append("memory: card %d -> %d MB, process %d -> %d MB" % (base[0], end[0], base[1], end[1]))
                    if end[0] > base[0] + GROWTH or end[1] > base[1] + GROWTH:
                        bad.append("memory grows")
            time.sleep(1)
            if on:
                n = used(s.text(), bad, "wrap")
                notes.append("wrap: %d launches, about %d times round the queue" % (n, n // QUEUE))
                if n and n < 8 * QUEUE:
                    open_.append("the queue went round fewer than 8 times: more --rounds")
            if m := card.BAD_LOG.search(s.text()):
                bad.append("%s: the server log says %r" % (label, m[0]))
        if two:
            for on in (False, True):
                label = "cards-" + ("on" if on else "off")
                with card.Server(build, out, label, model, args + ["--cards", "0,1"], {**COMMON, **(ON if on else {})}, observe=False, preload=[lib] if on else []) as s:
                    for i in range(max(4, a.rounds // 4)):
                        if [card.said(x) for x in two_slots(s, pair)[0]] != want:
                            bad.append("%s round %d: the text changed" % (label, i))
                            break
                if on:
                    used(s.text(), bad, "cards")
            notes.append("cards: the model on each of two cards, one chat on each")
        else:
            open_.append("two cards at once: needs a job with both cards")
    except (card.Stall, RuntimeError) as e:
        bad.append(str(e))
    return card.finish(out, bad, open_, notes, {"quant": a.quant, "build": ident})


if __name__ == "__main__":
    sys.exit(main())

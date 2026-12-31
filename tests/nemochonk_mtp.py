"""Compare g9-gen greedy IDs and generation times on a visible, isolated GPU."""
import argparse
import os
import pathlib
import re
import subprocess


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("sidecar")
    ap.add_argument("--gen", default="g9-gen")
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--baseline-gen", help="Unmodified g9-gen binary for the bare run")
    ap.add_argument("--prompt", default="Write a long essay about the history of agriculture.")
    args = ap.parse_args()
    if args.tokens < 3:
        ap.error("paired decoding needs at least three output tokens")
    args.output.mkdir(parents=True, exist_ok=True)
    ids = []
    seconds = []
    for name, extra in (("bare", []), ("mtp", ["--mtp-file", args.sidecar])):
        exe = args.baseline_gen if name == "bare" and args.baseline_gen else args.gen
        cmd = [exe, args.model, "--temp", "0", "--ctx", "8192", "-n", str(args.tokens),
               "-p", args.prompt] + extra
        run = subprocess.run(cmd, env=dict(os.environ, G9_NEMO_TRACE="1", G9_V4_SPILL_LOG="1"),
                             capture_output=True, text=True)
        (args.output / (name + ".log")).write_text(run.stderr)
        run.check_returncode()
        ids.append([int(x) for x in re.findall(r"^token=(\d+)$", run.stderr, re.M)])
        timing = re.search(r"generated (\d+) tokens in ([\d.]+) s", run.stderr)
        if not timing or int(timing[1]) != args.tokens or len(ids[-1]) != args.tokens:
            raise RuntimeError("incomplete generation, choose a longer prompt")
        seconds.append(float(timing[2]))
        print(name, timing[0], flush=True)
    for i, (a, b) in enumerate(zip(*ids)):
        if a != b:
            raise RuntimeError(f"greedy mismatch at {i}: {a} != {b}")
    stats = re.search(r"^NemoChonk MTP cycles=(\d+) accepted=(\d+) rejected=(\d+).*", run.stderr, re.M)
    if not stats or min(map(int, stats.groups())) < 1:
        raise RuntimeError("verification must exercise both decisions")
    print(stats[0])
    cycles, accepted, rejected = map(int, stats.groups())
    events = re.findall(r"^draft=(\d+) target=(\d+) accepted=([01])$", run.stderr, re.M)
    if len(events) != cycles or accepted + rejected != cycles:
        raise RuntimeError("inconsistent verification statistics")
    pos = 1  # initial token comes from the prefill row
    for draft, target, hit in events:
        if pos >= args.tokens or int(target) != ids[0][pos] or (draft == target) != bool(int(hit)):
            raise RuntimeError(f"inconsistent draft event at token {pos}")
        pos += 1 + int(hit)
    if pos not in (args.tokens, args.tokens + 1) or sum(int(x[2]) for x in events) != accepted:
        raise RuntimeError("missing cycle or inconsistent bonus count")
    print(f"PASS {args.tokens}/{args.tokens} greedy IDs, bare {args.tokens / seconds[0]:.3f} tok/s, "
          f"paired {args.tokens / seconds[1]:.3f} tok/s, ratio {seconds[0] / seconds[1]:.4f}x")


if __name__ == "__main__":
    main()

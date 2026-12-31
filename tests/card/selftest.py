#!/usr/bin/env python3
"""selftest.py: the card tests against a stand-in engine, no card and no model. A right run must pass and each planted mistake must be found."""
import concurrent.futures, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAKE = '"%s" "%s"' % (Path(sys.executable).as_posix(), (HERE / "fake.py").as_posix())
Q = lambda f, q="q4", parts="logits,replies,slots": ["qualify.py", f, "--quant", q, "--part", parts]
S = ["spec_observe.py", "--quant", "q4", "--depth", "2,4", "-n", "96"]
CASES = []      # (arguments, FAKE, exit code, text the summary must hold)
for f in ("r27", "r25", "fast", "q6exact", "penalty", "combined"):
    CASES += [(Q(f), "", 3, "NOT RUN part tools")]
CASES += [(Q("q6exact", "q5"), "", 3, "NOT RUN part tools"), (Q("fast", "q5"), "", 3, "NOT RUN"),
          (Q("r27"), "inactive", 1, "never ran"), (Q("r25"), "inactive", 1, "k_q4_r25_down never ran"), (Q("q6exact", "q5"), "inactive", 1, "k_q6x_router never ran"),
          (Q("r25"), "width", 1, "never ran 1 columns wide"), (Q("fast"), "stray", 1, "k_q4_r6_hc ran and should not have"),
          (Q("r25"), "logits", 3, "NOT bit-identical"), (Q("r27"), "logits+worse", 1, "worse than off"), (Q("r27"), "check-n", 1, "check-n"),
          (Q("fast"), "text", 1, "the text differs after"), (Q("r27"), "slots", 1, "two chats at once, the text differs"),
          (Q("penalty"), "nomtp", 1, "MTP did not run with penalties"), (Q("r27"), "log", 1, "the server log says"), (Q("r27"), "crash", 1, "exit"),
          (Q("combined", "q5"), "", 3, "NOT RUN part tools"), (Q("combined", "q5"), "inactive", 1, "k_q6x_router never ran"), (Q("combined"), "inactive", 1, "k_q4_r25_down never ran"),
          (Q("fast"), "head", 1, "MTP head: wanted"), ([*Q("fast"), "--head", "none"], "", 3, "INCOMPLETE"), (Q("fast"), "silent", 1, "did not say"), (Q("fast"), "forced", 1, "the defaults were on with G9_FAST=0"), (Q("combined"), "silent", 1, "did not say"), (Q("combined"), "nomtp", 1, "MTP did not run with penalties"), (Q("r25", parts="replies"), "", 3, "only checked with the logits part"),
          (S, "", 0, "VERDICT PASS"), (S, "counts", 1, "do not add up")]
L5 = lambda q, *more: ["qualify.py", "quant", "--quant", q, *more]
CASES += [(L5(q), "", 0, "VERDICT PASS") for q in ("q4m", "q3xl", "iq4", "iq2")] + [
          (L5("iq3", "--part", "logits,replies,slots"), "", 3, "NOT RUN part tools"), (L5("q4m", "--with", "r25,r27"), "", 0, "VERDICT PASS"),
          (L5("iq2"), "inactive", 1, "_prep/ never ran"), (L5("q4m"), "inactive", 1, "_combine/ never ran"), (L5("iq4", "--with", "r27"), "logits+worse", 1, "worse than off"),
          (L5("iq2", "--with", "r27"), "text", 1, "the text differs after"), (L5("iq4"), "forced", 1, "the defaults were on with G9_FAST=0")]
L6 = ["split_cancel.py", "--tokens", "2000"]
CASES += [(L6, "", 0, "VERDICT PASS"), (L6, "slow", 1, "idle only after"), (L6, "stale", 1, "differs from a fresh server's"), (L6, "log", 1, "the server log says"),
          ([*L6, "--only-old"], "", 0, "VERDICT PASS")]
L6 = ["lookup_copy.py", "--quant", "q4"]
CASES += [(L6, "", 0, "VERDICT PASS"), (L6, "text", 1, "the text differs from 2.2.2's lookup"), (L6, "slots", 1, "the text differs from alone"),
          (L6, "nocopy", 1, "did not copy more tokens"), (L6, "log", 1, "the server log says"), (L6, "head", 1, "MTP head: wanted")]
if len(sys.argv) > 1:       # the launch_args library, any file will do
    L = ["launch_args_safety.py", "--quant", "q4", "--lib", sys.argv[1], "--rounds", "8"]
    CASES += [(L, "", 0, "VERDICT PASS"), (L, "unused", 1, "1000 with arguments"), (L, "text", 1, "differs with the library")]


def one(case):
    args, fake, want, text = case
    with tempfile.TemporaryDirectory() as t:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("G9_", "GPUQ", "ROCR", "FAKE"))}
        env.update(CARD_OUT=t, CARD_SELFTEST="1", CARD_FAST_NEW=str(int("fast" in args)), FAKE=fake.split("+")[0], PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", **({"FAKE_WORSE": "1"} if "+" in fake else {}))
        p = subprocess.run([sys.executable, str(HERE / args[0]), *args[1:], "--fake", FAKE], env=env, capture_output=True, text=True, timeout=280)
        done = [json.loads(x.read_text(encoding="utf-8")) for x in Path(t).glob("*/result.json")]
        ok = p.returncode == want and text in p.stdout and len(done) == 1
        return ok, "%s %s FAKE=%s: exit %d, want %d and %r" % ("ok  " if ok else "FAIL", " ".join(args[:4]), fake or "-", p.returncode, want, text), "" if ok else (p.stdout[-900:] + p.stderr[-900:])


with concurrent.futures.ThreadPoolExecutor(8) as pool:
    res = list(pool.map(one, CASES))
for ok, line, more in res:
    print(line + ("\n" + more if more else ""))
print("%d of %d" % (sum(r[0] for r in res), len(res)))
sys.exit(not all(r[0] for r in res))

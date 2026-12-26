#!/usr/bin/env python3
"""Unattended tuner for the runtime switches of ruby-gfx900: ABBA-timed g9-gen runs, bit-parity gates, MI25 thermal limits.

  tune/autotune.py --model qwen4 --binary build/bin/g9-gen --gguf M.gguf --draft MTP.gguf --budget-min 480 --log results.jsonl
  tune/autotune.py --model glimmer --dry-run            # no GPU: simulated runs, simulated clock, a second or two

How it searches. One switch at a time against the best settings so far. A trial is up to --max-quads quads of four runs,
A B B A then B A A B, each run its own process: a drift that is linear over a quad cancels exactly. A candidate wins when the
one-sided 95 % bound of its gain is above zero and the mean gain is at least --min-gain. At the end the winning set is
measured again, on fresh runs, against the starting settings: that number is the one to quote, and without that second win
nothing is exported.

What a candidate must pass, however fast it is:
  text      the greedy reply is byte for byte the starting settings' (every timed run of it, not one sample)
  check-n   g9-gen --check-n: 0 columns differ, over at least one column (not NemoChonk: g9-gen has no --check-n there)
  hash      G9_LOGIT_HASH=1: the same hash of all decode logits (only when the binary has that switch)
check-n and the hash look at decode and draft checks, not at the batched prompt pass: a switch of the prompt kernels is held
by the reply alone. Before making one a default, also run g9-gen --check-pf and the KLD gate.

Switches the binary does not hold are skipped, not timed: an unknown G9_* variable does nothing, and timing it measures noise.
So are those of a one-card path when the model runs on two cards. --list-knobs shows what would be tried.

Safety. Before each run every card must be below --start-edge, and one that has reached --cool-hbm or --cool-junction first
cools HYSTERESIS degrees below them. During a run the sensors are read twice a second; at a --max-* limit the run is killed
and the tuner stops (exit 99, as mi25-thermal.sh). A sensor that cannot be read counts as too hot. A GPU error in the kernel
log also stops it (exit 98): a card in that state can take the host down (bench/verification/w12-track4.txt). A candidate that
was running when the host died is not tried again on resume. The defaults follow the tuner's own spec and are looser than the
watchdog's; for mi25-thermal.sh's: --cool-hbm 75 --cool-junction 80 --max-hbm 80 --max-junction 85 --max-edge 75.

In a container: --launcher 'docker run --rm --name tune --device=/dev/kfd --device=/dev/dri {env} -v /models:/models IMAGE'
--on-stop 'docker kill tune'. {env} becomes the -e VAR=value words.

The log is JSON lines; the same command with the same --log goes on where it stopped. Another binary, model file, prompt or
decision rule starts afresh in the same file. Exit codes: 0 done, 1 the starting settings fail their own checks, 2 usage, 98, 99, 130.
"""
import argparse
import collections
import contextlib
import hashlib
import json
import math
import mmap
import os
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import time

EXIT_BASELINE, EXIT_USAGE, EXIT_GPU, EXIT_THERMAL, EXIT_INT = 1, 2, 98, 99, 130
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MI25_IDS = ("0x6860", "0x6861")   # MI25, and WX 9100 / a flashed MI25: mi25-thermal.sh's list
HYSTERESIS = 8                    # C below the cool-down threshold before the next run
KERNEL_BAD = re.compile(r"page fault|ring .* timeout|gpu reset|VM_L2|Invalidation Time-out|DMA (Read|Write).*fault|LOCKUP", re.I)


class TuneError(Exception):
    code = EXIT_BASELINE


class UsageError(TuneError):
    code = EXIT_USAGE


class ThermalAbort(TuneError):
    code = EXIT_THERMAL


class GpuFault(TuneError):
    code = EXIT_GPU


class BudgetDone(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------- knobs
# Settings are one flat dict: "G9_*" keys are environment variables, "--*" keys are g9-gen flags.
# one_card: the code path is closed under G9_RSPLIT / G9_SPLIT / G9_TSPLIT. needs: any of these must be set for it to act.
# on: the only workload it can change (None: both). draft: it acts on the drafter.

class Knob:
    def __init__(self, name, *values, one_card=False, needs=(), on=None, draft=False):
        self.name, self.one_card, self.needs, self.on, self.draft = name, one_card, needs, on, draft
        self.options = [v if isinstance(v, dict) else {name: str(v)} for v in values]


P2P = [Knob("G9_RS_P2P", 1, 0), Knob("G9_RS_P2P_LONG", 0, on="pp"), Knob("G9_TS_G", 128, 512)]
EXP = ("G9_EXP_CACHE", "G9_EXP_CACHE_PCT", "G9_EXP_CACHE_GB")

TARGETS = {
    "qwen4": dict(
        split={"G9_RSPLIT": "0,1", "G9_KV_HOST": "1"}, draft="--mtp-file", flags={"--mtp": "auto"}, check_n=True,
        knobs=P2P + [
            Knob("G9_RS_MTP_H", 1, on="gen"), Knob("G9_RS_GDN_P4", 0, on="gen"), Knob("G9_Q4_GRAPH", 0, 2, on="gen"),
            Knob("G9_TS_F16", 1, on="pp"), Knob("G9_MTP_JOINT", 0, on="gen"), Knob("--mtp", 2, 3, 4, on="gen"),
            Knob("G9_EXP_PROMOTE", 8, 32, 64, needs=EXP), Knob("G9_EXP_MAX_SWAPS", 8, 32, needs=EXP),
            Knob("G9_R3_MOE", 3, 2, 1, one_card=True), Knob("G9_R8_FUSE", 1, one_card=True), Knob("G9_R9_VER", 1, one_card=True),
            Knob("G9_R11_PACK", 1, one_card=True), Knob("G9_R5_ROUTER", 1, one_card=True), Knob("G9_R6_HC", 1, one_card=True),
            # upstream v2.2.2 (docs/dev/upstream-v2.2.2-audit.md): tried once a port is in the binary
            Knob("G9_R13_GDN", 1, on="gen"), Knob("G9_R13_ATTN", 1, on="gen"), Knob("G9_R19_CAP", 1), Knob("G9_R22_SEG", 1),
            Knob("G9_R12_DOWN", 1, one_card=True, needs=("G9_R11_PACK",)),
            Knob("G9_R17_COMMIT", 1, one_card=True), Knob("G9_R17_KV", 1, one_card=True), Knob("G9_R17_ATTN", 1, one_card=True),
            Knob("G9_R19_IC", 1, one_card=True), Knob("G9_R19_HEAD", 1, one_card=True),
            Knob("G9_R20_GDN", 1, one_card=True), Knob("G9_R20_ATTN", 1, one_card=True, needs=("G9_R8_FUSE",)),
            Knob("G9_R23_QGRID", 1, one_card=True, needs=("G9_R8_FUSE",)),
            Knob("G9_R23_TAIL4", 1, one_card=True, on="pp", needs=("G9_R11_PACK",)),
        ]),
    "glimmer": dict(
        split={"G9_TSPLIT": "0,1"}, draft="--dflash-file", flags={}, check_n=True,
        knobs=P2P + [
            Knob("G9_GL_DFL_ADAPT", 0, on="gen", draft=True), Knob("--dflash-n-max", 11, 7, 5, on="gen", draft=True),
            Knob("G9_DFL_GRAPH", 0, on="gen", draft=True), Knob("G9_GL_GRAPH", 0, on="gen"), Knob("G9_GL_ATTN_V2", 0, on="gen"),
            Knob("G9_GL_W4_DB", 0, on="gen"), Knob("G9_GL_W4_P2", 48, 128, on="gen"), Knob("G9_GL_PF_PAD", 0, on="pp"),
        ]),
    "nemochonk": dict(
        split={"G9_RSPLIT": "0,1"}, draft=None, flags={}, check_n=False,
        knobs=[
            Knob("G9_NEMO_UB", 64, 256, 512, on="pp"), Knob("G9_EXP_PROMOTE", 4, 8, 32, 64), Knob("G9_EXP_MAX_SWAPS", 4, 8, 32),
            Knob("G9_NEMO_MV9", 0), Knob("G9_GRAPH", 0),
        ]),
    "qwen27b": dict(
        split={"G9_TSPLIT": "0,1"}, draft="--mtp-file", flags={"--mtp": "auto"}, check_n=True,
        knobs=P2P + [Knob("G9_PF_FA2", 1, on="pp"), Knob("G9_27B_GRAPH", 1, on="gen"), Knob("--mtp", 1, 2, 3, 4, on="gen"),
                     Knob("--mtp-gap", 1, 2, 3, on="gen")]),
}
# never on together: a long rewrite stalled the GPU with both (upstream CHANGELOG 2.2.2, cause unknown)
EXCLUSIVE = [{"G9_R5_ROUTER", "G9_R6_HC"}]
PROFILES = {"decode": ("gen",), "prefill": ("pp",), "mixed": ("gen", "pp")}


def label(settings):
    return " ".join("%s %s" % kv if kv[0].startswith("--") else "%s=%s" % kv for kv in sorted(settings.items())) or "(defaults)"


def binary_has(path, names):
    """Which of these variable names the program holds as whole C strings."""
    with open(path, "rb") as f, contextlib.closing(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)) as m:
        return {n for n in names if m.find(n.encode() + b"\0") >= 0}


def plan_knobs(target, base, present, only=None, profile="mixed", draft=True):
    """-> (knobs to try, [(name, why not)]). present: the names in the binary, or None (dry run: taken to hold all)."""
    two = any(base.get(k) for k in ("G9_RSPLIT", "G9_SPLIT", "G9_TSPLIT"))
    use, skip = [], []
    names = {k.name for k in TARGETS[target]["knobs"]}
    if only and set(only) - names:
        raise UsageError("no such knob for %s: %s" % (target, ", ".join(sorted(set(only) - names))))
    for k in TARGETS[target]["knobs"]:
        if only and k.name not in only:
            continue
        env = [n for o in k.options for n in o if not n.startswith("--")]
        if k.name in base and k.name not in TARGETS[target]["flags"]:
            skip.append((k.name, "fixed by --set"))
        elif present is not None and any(n not in present for n in env):
            skip.append((k.name, "not in this binary"))
        elif k.one_card and two:
            skip.append((k.name, "one-card path, closed on a split"))
        elif k.on and k.on not in PROFILES[profile]:
            skip.append((k.name, "does not act on the %s profile" % profile))
        elif k.draft and not draft:
            skip.append((k.name, "no --draft"))
        else:
            use.append(k)
    return use, skip


# --------------------------------------------------------------------------------------------------------- g9-gen output

GEN = re.compile(r"prefill (\d+) tokens ([\d.]+) s \(([\d.]+) tok/s\)\s+decode (\d+) tokens ([\d.]+) s \(([\d.]+) tok/s\)")
PP = re.compile(r"^pp ?(\d+)(?: @ depth \d+)?(?: run (\d+))?: ([\d.]+) s \(([\d.]+) tok/s\)", re.M)
CHECK_N = re.compile(r"check-n: (\d+) of (\d+) columns differ")
HASH = re.compile(r"decode logits: (\d+) rows, hash ([0-9a-f]{16})")


def rate(tokens, secs, tok_s):
    """tok/s from whichever printed number was rounded less: '20.11 s' or '19.9 tok/s'."""
    secs, tok_s = float(secs), float(tok_s)
    if secs > 0 and (tok_s <= 0 or 0.005 / secs < 0.05 / tok_s):
        return int(tokens) / secs
    return tok_s


def parse_gen(text):
    m = None
    for m in GEN.finditer(text):
        pass
    return None if not m or int(m[4]) <= 0 else (int(m[4]), rate(m[4], m[5], m[6]))


def parse_pp(text):
    runs = [m for m in PP.finditer(text) if m[2] != "0"]   # run 0 is the warm-up
    return len(runs) / sum(1 / rate(m[1], m[3], m[4]) for m in runs) if runs else None


def parse_check_n(text):
    """-> (columns that differ, columns compared) or None."""
    m = CHECK_N.search(text)
    return (int(m[1]), int(m[2])) if m else None


# ----------------------------------------------------------------------------------------------------------- statistics

T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833)   # one-sided 95 %, 1 .. 9 degrees of freedom


def quad_effect(a, b):
    """log(B / A) of one quad from its two A and two B rates. The mean run number of A and of B is the same, so a rate that
    drifts log-linearly over the four runs drops out."""
    if len(a) != 2 or len(b) != 2 or min(a + b) <= 0:
        raise ValueError("a quad is two A and two B rates above zero")
    return (math.log(b[0]) + math.log(b[1]) - math.log(a[0]) - math.log(a[1])) / 2


Decision = collections.namedtuple("Decision", "verdict mean lo hi")


def decide(effects, min_gain=0.01, min_quads=2, max_quads=4, noise=0.005, futility=0.01):
    """win / no-gain / unclear / more. noise: the least standard deviation assumed for a quad (two quads can agree by luck)."""
    n = len(effects)
    mean = sum(effects) / n if n else 0.0
    lo, hi = -math.inf, math.inf
    if n >= 2:
        half = T95[min(n - 1, len(T95)) - 1] * max(statistics.stdev(effects), noise) / math.sqrt(n)
        lo, hi = mean - half, mean + half
    goal = math.log1p(min_gain)
    if n >= max(2, min_quads) and lo > 0 and mean >= goal:
        verdict = "win"
    elif n and (hi < goal or mean <= -futility and n < 2):
        verdict = "no-gain"
    else:
        verdict = "unclear" if n >= max_quads else "more"
    return Decision(verdict, mean, lo, hi)


# -------------------------------------------------------------------------------------------------------------- thermals

Temps = collections.namedtuple("Temps", "edge junction hbm")   # C, the hottest card


class Hwmon:
    def __init__(self, root=None):
        root = root or os.environ.get("HWMON_ROOT", "/sys/class/hwmon")
        self.cards = []
        for h in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            h = os.path.join(root, h)
            if self._read(h, "name") == "amdgpu" and self._read(h, "device", "device") in MI25_IDS:
                self.cards.append(h)

    @staticmethod
    def _read(*path):
        try:
            with open(os.path.join(*path)) as f:
                return f.read().strip()
        except OSError:
            return None

    def read(self):
        """Temps, or None when any sensor of any card gives no sensible value."""
        rows = []
        for h in self.cards:
            v = [self._read(h, "temp%d_input" % i) for i in (1, 2, 3)]
            if not all(x and x.isdigit() and 0 < int(x) < 200000 for x in v):
                return None
            rows.append([int(x) / 1000 for x in v])
        return Temps(*map(max, zip(*rows))) if rows else None


Limits = collections.namedtuple("Limits", "start_edge cool_hbm cool_junction max_edge max_junction max_hbm cool_timeout")


class Guard:
    def __init__(self, sensors, limits, clock, say=lambda s: None):
        self.sensors, self.lim, self.clock, self.say = sensors, limits, clock, say
        self.misses, self.peak = 0, None

    def sample(self, misses_ok=0):
        """One reading; raises at an emergency limit, or after more than misses_ok unreadable ones in a row."""
        t = self.sensors.read()
        if t is None:
            self.misses += 1
            if self.misses > misses_ok:
                raise ThermalAbort("cannot read the temperature sensors")
            return None
        self.misses = 0
        self.peak = t if self.peak is None else Temps(*map(max, self.peak, t))
        if t.edge >= self.lim.max_edge or t.junction >= self.lim.max_junction or t.hbm >= self.lim.max_hbm:
            raise ThermalAbort("edge %.0f C, junction %.0f C, HBM2 %.0f C: an emergency limit (%d / %d / %d) is reached" % (
                *t, self.lim.max_edge, self.lim.max_junction, self.lim.max_hbm))
        return t

    def wait_ready(self):
        """Blocks until the cards may start a run. -> (Temps, seconds waited)"""
        t0, hot, told = self.clock.time(), False, False
        while True:
            t, L = self.sample(misses_ok=2), self.lim
            if t is None:
                self.clock.sleep(2)
                continue
            hot = hot or t.hbm >= L.cool_hbm or t.junction >= L.cool_junction
            if hot and t.hbm <= L.cool_hbm - HYSTERESIS and t.junction <= L.cool_junction - HYSTERESIS:
                hot = False
            waited = self.clock.time() - t0
            if not hot and (not L.start_edge or t.edge < L.start_edge):
                return t, waited
            if waited >= L.cool_timeout:
                raise ThermalAbort("still edge %.0f C, junction %.0f C, HBM2 %.0f C after cooling for %.0f s" % (*t, waited))
            if hot and not told:
                self.say("cooling down: junction %.0f C, HBM2 %.0f C" % (t.junction, t.hbm))
                told = True
            self.clock.sleep(2)


# ------------------------------------------------------------------------------------------------------------ running it

Run = collections.namedtuple("Run", "rc out err")   # rc None: timed out


class RealRunner:
    def __init__(self, launcher="", on_stop="", lock="/tmp/bench.lock", say=lambda s: None):
        self.launcher, self.on_stop, self.lock, self.say = shlex.split(launcher), on_stop, lock, say
        self.klog = None
        if self.launcher and "{env}" not in self.launcher:
            raise UsageError("--launcher needs the word {env}, or the settings never reach the program")

    def run(self, cmd, env, timeout, guard):
        # an inherited G9_* would be part of every run without being in any record
        full = {k: v for k, v in os.environ.items() if not k.startswith("G9_")}
        full.update(env)
        if self.launcher:
            words = [w for k, v in sorted(env.items()) for w in ("-e", "%s=%s" % (k, v))]
            cmd = [x for w in self.launcher for x in (words if w == "{env}" else [w])] + cmd
        since = int(time.time())
        with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, env=full, start_new_session=True)
            end, rc = time.monotonic() + timeout, None
            try:
                while rc is None and time.monotonic() < end:
                    guard.sample(misses_ok=2)
                    try:
                        rc = p.wait(0.5)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if p.poll() is None:
                    self.stop(p)
            text = []
            for f in (fo, fe):
                f.seek(0)
                text.append(f.read().decode("utf-8", "replace"))
        bad = self.kernel_errors(since)
        if bad:
            raise GpuFault("%d GPU or IOMMU errors in the kernel log" % bad)
        return Run(rc, *text)

    def stop(self, p):
        def send(name):
            with contextlib.suppress(OSError):
                if hasattr(os, "killpg"):
                    os.killpg(p.pid, getattr(signal, name))
                else:
                    p.kill()
        send("SIGTERM")
        if self.on_stop:
            subprocess.run(self.on_stop, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            send("SIGKILL")
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(10)   # a process stuck in the driver does not die: the caller goes on to report it

    def kernel_errors(self, since):
        if self.klog is None:   # the first of the two that shows anything: without the right to, journalctl says nothing and exits 0
            self.klog = next((c for c in (["sudo", "-n", "dmesg"], ["journalctl", "-k", "-q"]) if self._lines(c)), [])
            if not self.klog:
                self.say("WARNING: cannot read the kernel log (sudo -n dmesg, journalctl -k): GPU faults will not be noticed there")
        return sum(bool(KERNEL_BAD.search(x)) for x in self._lines(self.klog + ["--since", "@%d" % since])) if self.klog else 0

    @staticmethod
    def _lines(cmd):
        try:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return []
        return r.stdout.splitlines() if r.returncode == 0 else []

    @contextlib.contextmanager
    def exclusive(self):
        """The lock the repo's other GPU scripts hold while they measure."""
        try:
            import fcntl
        except ImportError:
            yield
            return
        try:
            f = open(self.lock, "a")
        except PermissionError:   # another user's file in /tmp: a read handle locks just as well
            f = open(self.lock)
        with f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s


class FakeSensors:
    """Warms by a run, cools with the clock."""
    def __init__(self, clock, idle=34.0):
        self.clock, self.idle, self.heat, self.at = clock, idle, 0.0, 0.0

    def read(self):
        self.heat *= math.exp(-(self.clock.time() - self.at) / 40)
        self.at = self.clock.time()
        return Temps(self.idle + 0.5 * self.heat, self.idle + 0.95 * self.heat, self.idle + 0.8 * self.heat)


class MockRunner:
    """g9-gen's output formats without a GPU. effects: {"NAME=value": log gain}; wrong: settings that change the logits;
    crash: settings that exit 1. The speed drifts down with every run and has a little noise."""
    def __init__(self, target, clock, sensors, effects=None, wrong=(), crash=(), drift=-0.001, noise=0.001, seed=0, run_s=40, warm=62):
        self.target, self.clock, self.sensors = target, clock, sensors
        self.effects, self.wrong, self.crash = effects or {}, set(wrong), set(crash)
        self.drift, self.noise, self.rng, self.run_s, self.warm = drift, noise, random.Random(seed), run_s, warm
        self.calls = []

    @contextlib.contextmanager
    def exclusive(self):
        yield

    def run(self, cmd, env, timeout, guard):
        on = {"%s=%s" % kv for kv in env.items()} | {"%s=%s" % x for x in zip(cmd, cmd[1:]) if x[0].startswith("--")}
        self.calls.append((cmd, env))
        self.clock.sleep(self.run_s)
        if self.sensors:
            self.sensors.read()
            self.sensors.heat = max(self.sensors.heat, self.warm)
        guard.sample()
        if on & self.crash:
            return Run(1, "", "g9-gen: out of memory\n")
        bad = bool(on & self.wrong)
        if "--check-n" in cmd:
            cols = 24
            if self.target == "glimmer":
                return Run(2 if bad else 0, "", "check-n: %d of %d columns differ\n" % (3 * bad, cols))
            h = "decode logits: %d rows, hash %016x\n" % (cols, 0xabc + bad) if env.get("G9_LOGIT_HASH") else ""
            return Run(3 * bad, h + "check-n: %d of %d columns differ from decode() (max |diff| 0) -> %s\n" % (
                3 * bad, cols, "FAIL" if bad else "PASS"), "")
        gain = sum(self.effects.get(x, 0) for x in on)
        r = 100 * math.exp(gain + self.drift * len(self.calls) + self.rng.gauss(0, self.noise))
        if "--pp" in cmd:
            n = int(cmd[cmd.index("--pp") + 1])
            line = "pp %d run %d: %.2f s (%.1f tok/s)\n" if self.target == "nemochonk" else "pp%d @ depth 0 run %d: %.3f s (%.1f tok/s)\n"
            return Run(0, "", "".join(line % (n, i, n / r, r) for i in range(2)))
        n = int(cmd[cmd.index("-n") + 1])
        # the reply still looks right when only the logits moved: the case that needs --check-n / the hash
        text = "simulated reply" if self.target != "nemochonk" or not bad else "another reply"
        return Run(0, text, "\n\nprefill 4000 tokens %.2f s (%.1f tok/s)   decode %d tokens %.2f s (%.1f tok/s)\n" % (
            4000 / r, r, n, n / r, r))


def dry_scenario(knobs):
    """The simulated truth of --dry-run: the first option helps, the second is the fastest and wrong, the third crashes."""
    opts = ["%s=%s" % kv for k in knobs for o in k.options for kv in o.items()]
    rng = random.Random(900)
    effects = {o: rng.uniform(-0.02, 0.004) for o in opts}
    effects.update(zip(opts, (0.05, 0.09)))
    return dict(effects=effects, wrong=opts[1:2], crash=opts[2:3])


# ------------------------------------------------------------------------------------------------------------- the log

class Log:
    def __init__(self, path):
        self.path, self.records, tail = path, [], b"\n"
        if os.path.exists(path):
            with open(path, "rb") as f:
                for line in f:
                    tail = line
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue   # cut short by a crash
                    if isinstance(r, dict) and "t" in r:
                        self.records.append(r)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        if not tail.endswith(b"\n"):
            self.f.write("\n")

    def add(self, **rec):
        self.records.append(rec)
        self.f.write(json.dumps(rec, sort_keys=True) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


# ------------------------------------------------------------------------------------------------------------ the tuner

Reject = collections.namedtuple("Reject", "verdict reason")


class Tuner:
    def __init__(self, cfg, runner, guard, clock, log, knobs, skipped=(), say=print):
        """cfg: target, profile, base (settings), cmd (program and its fixed arguments), prompt, n, ctx, pp, timeout,
        budget_s, min_gain, min_quads, max_quads, has_hash, ident (what makes two sessions comparable), dry"""
        self.c, self.runner, self.guard, self.clock, self.log = cfg, runner, guard, clock, log
        self.knobs, self.skipped, self.say = knobs, list(skipped), say
        self.fp = hashlib.sha256(json.dumps([cfg.ident, cfg.base, cfg.profile, cfg.dry], sort_keys=True).encode()).hexdigest()[:16]
        self.done, self.quads = {}, {}
        self.best, self.accepted, self.trials = {}, [], []
        self.confirm, self.status = None, "started"
        self.ref_text, self.ref_hash = None, None
        self.t0, self.n_runs, self.run_time = clock.time(), 0, 0.0
        self._replay()

    # ---- log

    def rec(self, t, **kw):
        self.log.add(t=t, fp=self.fp, dry_run=self.c.dry, **kw)

    def _replay(self):
        open_key, self.old_ref = None, None
        for r in self.log.records:
            if r.get("fp") != self.fp:
                continue
            if r["t"] == "begin":
                open_key = r["key"]
            elif r["t"] == "quad":
                self.quads.setdefault(r["key"], {})[r["i"]] = r
            elif r["t"] == "trial":
                self.done[r["key"]] = r
                open_key = None
            elif r["t"] == "end":
                open_key = None
            elif r["t"] == "ref":
                self.old_ref = r
        # neither a verdict nor an orderly end: the host or the tuner died while this candidate ran
        self.unclean = open_key

    # ---- one run

    def launch(self, settings, *extra, env=()):
        s = {**self.c.base, **settings}
        e = {k: v for k, v in s.items() if not k.startswith("--")}
        e.update(env)
        flags = [w for k, v in sorted(s.items()) if k.startswith("--") for w in (k, v)]
        t0 = self.clock.time()
        self.guard.wait_ready()
        r = self.runner.run(self.c.cmd + flags + ["--ctx", str(self.c.ctx), *extra], e, self.c.timeout, self.guard)
        self.n_runs += 1
        self.run_time += self.clock.time() - t0
        return r

    def failed(self, r):
        if r.rc is None:
            return Reject("timeout", "no end after %d s" % self.c.timeout)
        if r.rc:
            last = [x for x in r.err.splitlines() if x.strip()][-1:]
            return Reject("crash", "exit %d: %s" % (r.rc, (last or ["no message"])[0][:200]))
        return None

    def generate(self, settings):
        """-> (decode rate, text id) or a Reject."""
        r = self.launch(settings, "--temp", "0", "-f", self.c.prompt, "-n", str(self.c.n))
        bad = self.failed(r)
        got = parse_gen(r.err)
        if bad or not got or not r.out:
            return bad or Reject("crash", "no reply or no speed line")
        return got[1], "%d:%s" % (got[0], hashlib.sha256(r.out.encode()).hexdigest()[:16])

    def measure(self, settings):
        """The profile's rate (geometric mean of its workloads) or a Reject."""
        logs = []
        for w in PROFILES[self.c.profile]:
            if w == "gen":
                got = self.generate(settings)
                if isinstance(got, Reject):
                    return got
                if got[1] != self.ref_text:
                    return Reject("wrong", "the greedy reply is not the starting settings'")
                logs.append(math.log(got[0]))
            else:
                r = self.launch(settings, "--pp", str(self.c.pp))
                v = parse_pp(r.err)
                if self.failed(r) or not v:
                    return self.failed(r) or Reject("crash", "no pp line")
                logs.append(math.log(v))
        return math.exp(sum(logs) / len(logs))

    def logits(self, settings):
        """--check-n (and the logit hash). -> (Reject or None, hash)"""
        # check-n keeps a row of logits a prompt token in host RAM: 2800 tokens, as bench/verify/w12_gates.sh
        env = {"G9_PROMPT_MAX": "2800", **({"G9_LOGIT_HASH": "1"} if self.c.has_hash else {})}
        r = self.launch(settings, "--temp", "0", "-f", self.c.prompt, "--check-n", env=env)
        text = r.out + "\n" + r.err
        cols, h = parse_check_n(text), HASH.search(text)
        if cols and cols[0]:
            return Reject("wrong", "check-n: %d of %d columns differ" % cols), None
        if self.failed(r):
            return self.failed(r), None
        if not cols or not cols[1]:
            return Reject("wrong", "check-n compared nothing"), None
        if self.c.has_hash and (not h or not int(h[1])):
            return Reject("wrong", "no logit hash was printed"), None
        return None, h and h[2]

    def gate(self, settings):
        """The full parity check of a winner. -> Reject or None"""
        got = self.generate(settings)
        if isinstance(got, Reject):
            return got
        if got[1] != self.ref_text:
            return Reject("wrong", "the greedy reply is not the starting settings'")
        if TARGETS[self.c.target]["check_n"]:
            bad, h = self.logits(settings)
            if bad:
                return bad
            if h != self.ref_hash:
                return Reject("wrong", "logit hash %s, the starting settings' is %s" % (h, self.ref_hash))
        return None

    # ---- the starting settings

    def reference(self):
        """Their reply twice (it must repeat, or no parity check means anything), and their own check-n."""
        self.say("checking the starting settings: %s" % label(self.c.base))
        a, b = self.generate({}), self.generate({})
        for x in (a, b):
            if isinstance(x, Reject):
                raise TuneError("the starting settings fail: %s" % x.reason)
        if a[1] != b[1]:
            raise TuneError("the starting settings give two different greedy replies: parity cannot be checked")
        self.ref_text = a[1]
        if TARGETS[self.c.target]["check_n"]:
            bad, self.ref_hash = self.logits({})
            if bad:
                raise TuneError("the starting settings fail: %s" % bad.reason)
        now = dict(text=self.ref_text, hash=self.ref_hash)
        if self.old_ref and any(self.old_ref.get(k) != v for k, v in now.items()):
            raise TuneError("the starting settings no longer give the reply in %s: use another --log" % self.log.path)
        self.rec("ref", **now)

    # ---- trials

    def out_of_time(self):
        keep = 4 * self.c.min_quads * self.run_time / max(1, self.n_runs) * len(PROFILES[self.c.profile]) if self.accepted else 0
        return self.clock.time() - self.t0 + keep >= self.c.budget_s

    def quad(self, i, base, cand):
        """Four runs. -> (A rates, B rates) or the candidate's Reject"""
        rates = {"A": [], "B": []}
        self.guard.peak = None
        with self.runner.exclusive():
            for x in "ABBA" if i % 2 == 0 else "BAAB":
                v = self.measure(cand if x == "B" else base)
                if isinstance(v, Reject):
                    if x == "B":
                        return v
                    raise TuneError("the settings to beat (%s) fail: %s" % (label(base), v.reason))
                rates[x].append(v)
        return rates["A"], rates["B"]

    def trial(self, kind, base, cand, budget=True):
        key = hashlib.sha256(json.dumps([self.fp, kind, base, cand], sort_keys=True).encode()).hexdigest()[:16]
        rec = self.done.get(key)
        if not rec:
            rec = dict(key=key, kind=kind, base=base, cand=cand, reason="", gain=None, lo=None, hi=None, quads=0)
            if key == self.unclean:
                rec.update(verdict="unclean", reason="the last session died while this ran; not tried again")
            else:
                self.say("%s: %s" % (kind, label({k: v for k, v in cand.items() if base.get(k) != v})))
                self.rec("begin", key=key)
                try:
                    self._measure_trial(key, rec, base, cand, budget)
                except GpuFault as e:   # on record before the tuner stops, so that a resume does not run it again
                    rec.update(verdict="gpu-fault", reason=str(e))
                    self.rec("trial", **rec)
                    self.trials.append(rec)
                    raise
            self.rec("trial", **rec)
            self.done[key] = rec
        self.trials.append(rec)
        self.say("  %-8s %s%s" % (rec["verdict"], span(rec), rec["reason"] and "  " + rec["reason"]))
        return rec

    def _measure_trial(self, key, rec, base, cand, budget):
        effects, known = [], self.quads.get(key, {})
        while True:
            i = len(effects)
            if i in known:
                a, b = known[i]["a"], known[i]["b"]
            else:
                if budget and self.out_of_time():
                    raise BudgetDone
                got = self.quad(i, base, cand)
                if isinstance(got, Reject):
                    rec.update(got._asdict())
                    return
                a, b = got
                self.rec("quad", key=key, i=i, order="ABBA" if i % 2 == 0 else "BAAB", a=a, b=b, peak=self.guard.peak)
            effects.append(quad_effect(a, b))
            d = decide(effects, self.c.min_gain, self.c.min_quads, self.c.max_quads)
            rec.update(verdict=d.verdict, quads=len(effects), gain=pct(d.mean), lo=pct(d.lo), hi=pct(d.hi))
            if d.verdict != "more":
                break
        if rec["verdict"] == "win":
            with self.runner.exclusive():
                bad = self.gate(cand)
            if bad:
                rec.update(bad._asdict())

    def candidates(self):
        for k in self.knobs:
            for o in k.options:
                cand = {**self.best, **o}
                on = {n for n, v in {**self.c.base, **cand}.items() if v != "0"}
                if any(self.best.get(n, self.c.base.get(n)) == v for n, v in o.items()) or any(x <= on for x in EXCLUSIVE):
                    continue
                if k.needs and not any({**self.c.base, **self.best}.get(n, "0") != "0" for n in k.needs):
                    self.skipped.append((k.name, "does nothing without " + " or ".join(k.needs)))
                    break
                yield cand

    def search(self):
        self.rec("session", target=self.c.target, profile=self.c.profile, base=self.c.base, ident=self.c.ident)
        for name, why in self.skipped:
            self.say("skipped %s: %s" % (name, why))
        with self.runner.exclusive():
            self.reference()
        self.status = "complete"
        try:
            for cand in self.candidates():
                rec = self.trial("trial", dict(self.best), cand)
                if rec["verdict"] == "win":
                    self.accepted.append(rec)
                    self.best = cand
        except BudgetDone:
            self.status = "stopped at the time budget"
        if self.best:
            self.confirm = self.trial("confirm", {}, self.best, budget=False)
        self.rec("end", status=self.status)

    def run(self):
        """-> exit code; the status says what happened."""
        try:
            self.search()
            return 0
        except (TuneError, KeyboardInterrupt) as e:
            code = getattr(e, "code", EXIT_INT)
            self.status = "stopped: %s" % (e if code != EXIT_INT else "interrupted")
            self.rec("end", status=self.status)
            return code

    @property
    def confirmed(self):
        return bool(self.confirm and self.confirm["verdict"] == "win")


def pct(x):
    return round(100 * math.expm1(x), 3) if math.isfinite(x) else None


def span(rec):
    if rec["gain"] is None:
        return "-"
    return "%+.1f %%" % rec["gain"] + ("" if rec["lo"] is None else " (%+.1f .. %+.1f)" % (rec["lo"], rec["hi"]))


# -------------------------------------------------------------------------------------------------------------- reports

def outcome(t):
    if not t.best:
        return "No setting beat the starting ones: keep them."
    if t.confirmed:
        return "Confirmed against the starting settings on fresh runs: **%s**, %d quads." % (span(t.confirm), t.confirm["quads"])
    why = "not measured" if not t.confirm else "%s, %s" % (t.confirm["verdict"], t.confirm["reason"] or span(t.confirm))
    return "**Not confirmed** against the starting settings (%s): keep the starting ones." % why


def env_file(t):
    c, live = t.c, t.confirmed and not t.c.dry
    out = ["# ruby-gfx900 autotune: %s, profile %s" % (c.target, c.profile)]
    if c.dry:
        out.append("# SIMULATED (--dry-run): these numbers were never measured, so every line stays a comment")
    out.append("# " + outcome(t).replace("**", ""))
    lead = "" if live else "# "
    s = {**c.base, **t.best}
    out += ["%sexport %s=%s" % (lead, k, shlex.quote(v)) for k, v in sorted(s.items()) if not k.startswith("--")]
    flags = " ".join("%s %s" % (k, shlex.quote(v)) for k, v in sorted(s.items()) if k.startswith("--"))
    if flags:
        out.append("%sexport RUBY_TUNED_ARGS=%s   # add to the g9-gen / g9-server command" % (lead, shlex.quote(flags)))
    return "\n".join(out) + "\n"


def summary(t):
    c = t.c
    out = ["# Autotune: %s, %s" % (c.target, c.profile), ""]
    if c.dry:
        out += ["> **SIMULATED** (`--dry-run`): no GPU ran. Nothing here is a measurement.", ""]
    checks = "greedy reply" + (", `--check-n`" if TARGETS[c.target]["check_n"] else "") + (", logit hash" if t.ref_hash else "")
    out += [outcome(t), "", "- Status: %s; %d runs in %.0f min" % (t.status, t.n_runs, (t.clock.time() - t.t0) / 60),
            "- Starting settings: `%s`" % label(c.base), "- Best found: `%s`" % label(t.best), "- Parity checks of a winner: %s" % checks]
    if not TARGETS[c.target]["check_n"]:
        out.append("- g9-gen has no `--check-n` for this model, so parity rests on the reply text alone, which is a weaker check")
    out += ["", "| Candidate | Change | Result | Gain (95 % bounds, one-sided) | Quads | Why |", "| :--- | :--- | :--- | ---: | ---: | :--- |"]
    for r in t.trials:
        diff = {k: v for k, v in r["cand"].items() if r["base"].get(k) != v}
        out.append("| %s | `%s` | %s | %s | %d | %s |" % (
            r["kind"], label(diff), "accepted" if r["verdict"] == "win" else r["verdict"], span(r), r["quads"], r["reason"].replace("|", "/")))
    n = sum(r["kind"] == "trial" for r in t.trials)
    out += ["", "%d candidates were tried, so one can look good by luck: quote the confirmed number, not a row's." % n]
    if t.skipped:
        out += ["", "Not tried:", ""] + ["- `%s`: %s" % x for x in dict.fromkeys(t.skipped)]
    return "\n".join(out) + "\n"


def write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


# -------------------------------------------------------------------------------------------------------------- command

def file_id(path, whole=True):
    """A model file by name, size and time (it can be 50 GB); a small one by its bytes."""
    if not path:
        return None
    if whole:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    st = os.stat(path)
    return [os.path.basename(path), st.st_size, int(st.st_mtime)]


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(TARGETS), help="what to tune")
    p.add_argument("--profile", choices=sorted(PROFILES), default="decode", help="what to make faster (default decode)")
    p.add_argument("--binary", default=os.path.join(ROOT, "build", "bin", "g9-gen"), help="g9-gen (default build/bin/g9-gen)")
    p.add_argument("--gguf", help="the model file")
    p.add_argument("--draft", help="MTP head (qwen4, qwen27b) or DFlash-2 drafter (glimmer)")
    p.add_argument("--cards", type=int, choices=(1, 2), default=2)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="a G9_* variable fixed for every run")
    p.add_argument("--knobs", help="only these, comma separated")
    p.add_argument("--list-knobs", action="store_true", help="print what would be tried, and stop")
    p.add_argument("--budget-min", type=float, default=480, help="stop searching after this many minutes (default 480); the last confirmation can run past it")
    p.add_argument("--dry-run", action="store_true", help="simulate the program, the sensors and the clock")
    p.add_argument("--log", help="JSON lines log, resumed if it exists (default autotune-MODEL-PROFILE.jsonl)")
    p.add_argument("--out-env", help="shell exports (default: the log's name with .env)")
    p.add_argument("--out-md", help="summary (default: the log's name with .md)")
    p.add_argument("--prompt", default=os.path.join(ROOT, "tests", "longprompt.txt"))
    p.add_argument("-n", type=int, default=400, help="tokens to generate a run")
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--pp", type=int, default=8192, help="prompt tokens of the prefill workload")
    p.add_argument("--timeout", type=float, default=1200, help="seconds a run may take, loading included")
    p.add_argument("--min-gain", type=float, default=1.0, help="percent (default 1)")
    p.add_argument("--min-quads", type=int, default=2)
    p.add_argument("--max-quads", type=int, default=4)
    p.add_argument("--launcher", default="", help="command before the program, with the word {env}")
    p.add_argument("--on-stop", default="", help="shell command that also runs when a run is killed (docker kill NAME)")
    p.add_argument("--start-edge", type=float, default=50, help="start a run only below this edge temperature (default 50; 0: any)")
    p.add_argument("--cool-hbm", type=float, default=82)
    p.add_argument("--cool-junction", type=float, default=92)
    p.add_argument("--max-hbm", type=float, default=88)
    p.add_argument("--max-junction", type=float, default=98)
    p.add_argument("--max-edge", type=float, default=80)
    p.add_argument("--cool-timeout", type=float, default=900, help="give up when the cards are not cool after this many seconds")
    a = p.parse_args(argv)
    if not 2 <= a.min_quads <= a.max_quads <= len(T95) + 1:
        p.error("2 <= --min-quads <= --max-quads <= %d" % (len(T95) + 1))
    if a.max_hbm <= a.cool_hbm or a.max_junction <= a.cool_junction:
        p.error("--max-hbm / --max-junction must be above --cool-hbm / --cool-junction")
    if a.pp + 64 > a.ctx:
        p.error("--ctx must hold --pp and 64 tokens more")
    for s in a.set:
        if not re.fullmatch(r"G9_[A-Z0-9_]+=.*", s):
            p.error("--set wants G9_NAME=VALUE, not %r" % s)
    if not a.dry_run and not a.list_knobs and not a.gguf:
        p.error("--gguf is needed (or --dry-run)")
    if a.draft and not TARGETS[a.model]["draft"]:
        p.error("%s has no drafter" % a.model)
    a.log = a.log or "autotune-%s-%s%s.jsonl" % (a.model, a.profile, ".dry" if a.dry_run else "")
    stem = os.path.splitext(a.log)[0]
    a.out_env, a.out_md = a.out_env or stem + ".env", a.out_md or stem + ".md"
    if len({os.path.abspath(x) for x in (a.log, a.out_env, a.out_md)}) < 3:
        p.error("--log, --out-env and --out-md must be three files")
    return a


def main(argv=None):
    a = parse_args(argv)
    T = TARGETS[a.model]

    def say(s):
        print("autotune: " + s, flush=True)

    base = {**(T["split"] if a.cards == 2 else {}), **T["flags"], **dict(s.split("=", 1) for s in a.set)}
    try:
        for f in [] if a.dry_run else [a.binary, a.prompt] + [x for x in (a.gguf, a.draft) if x]:
            if not os.path.isfile(f):
                raise UsageError("no file %s" % f)
        env_names = {n for k in T["knobs"] for o in k.options for n in o if not n.startswith("--")}
        present = None if a.dry_run else binary_has(a.binary, env_names | {"G9_LOGIT_HASH"})
        if present is not None and not present & env_names:
            raise UsageError("%s holds none of the G9_* names: give g9-gen itself, not a script around it (see --launcher)" % a.binary)
        knobs, skipped = plan_knobs(a.model, base, present, a.knobs.split(",") if a.knobs else None,
                                    a.profile, bool(a.draft) or a.dry_run)
        if a.list_knobs:
            for k in knobs:
                print("try   %-18s %s" % (k.name, "  ".join(v for o in k.options for v in o.values())))
            for name, why in skipped:
                print("skip  %-18s %s" % (name, why))
            return 0
        lim = Limits(a.start_edge, a.cool_hbm, a.cool_junction, a.max_edge, a.max_junction, a.max_hbm, a.cool_timeout)
        if a.dry_run:
            clock = FakeClock()
            sensors = FakeSensors(clock)
            runner = MockRunner(a.model, clock, sensors, **dry_scenario(knobs))
        else:
            clock, sensors = time, Hwmon()
            runner = RealRunner(a.launcher, a.on_stop, say=say)
            mine = sorted(k for k in os.environ if k.startswith("G9_"))
            if mine:
                say("not passed on from your shell (use --set): " + " ".join(mine))
            if not sensors.cards:
                raise UsageError("no MI25 / WX 9100 sensors under /sys/class/hwmon: not running without a temperature reading")
            if len(sensors.cards) < a.cards:
                raise UsageError("%d MI25 found, --cards %d" % (len(sensors.cards), a.cards))
        ident = dict(target=a.model, n=a.n, ctx=a.ctx, pp=a.pp, launcher=a.launcher,
                     rules=[a.min_gain, a.min_quads, a.max_quads])
        if not a.dry_run:
            ident.update(binary=file_id(a.binary), prompt=file_id(a.prompt), gguf=file_id(a.gguf, False), draft=file_id(a.draft, False))
        cfg = argparse.Namespace(
            target=a.model, profile=a.profile, base=base, prompt=a.prompt, n=a.n, ctx=a.ctx, pp=a.pp, timeout=a.timeout, ident=ident,
            cmd=[a.binary, a.gguf or "MODEL.gguf"] + ([T["draft"], a.draft] if a.draft else []), budget_s=a.budget_min * 60,
            min_gain=a.min_gain / 100, min_quads=a.min_quads, max_quads=a.max_quads, dry=a.dry_run,
            has_hash=T["check_n"] and a.model != "glimmer" and (a.dry_run or "G9_LOGIT_HASH" in present))
    except TuneError as e:
        say(str(e))
        return e.code

    def on_term(*_):
        raise KeyboardInterrupt
    old = signal.signal(signal.SIGTERM, on_term)
    log = Log(a.log)
    try:
        t = Tuner(cfg, runner, Guard(sensors, lim, clock, say), clock, log, knobs, skipped, say)
        code = t.run()
        write(a.out_env, env_file(t))
        write(a.out_md, summary(t))
    finally:
        log.close()
        signal.signal(signal.SIGTERM, old)
    say("%s%s" % ("SIMULATED. " if a.dry_run else "", t.status))
    say(outcome(t).replace("**", ""))
    say("wrote %s, %s, %s" % (a.log, a.out_env, a.out_md))
    return code


if __name__ == "__main__":
    sys.exit(main())

"""tune/autotune.py without a GPU: python -m unittest tests/test_autotune.py"""
import argparse
import contextlib
import io
import json
import math
import os
import random
import signal
import stat
import sys
import tempfile
import textwrap
import time
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tune"))
import autotune as at   # noqa: E402

LIM = at.Limits(start_edge=50, cool_hbm=82, cool_junction=92, max_edge=80, max_junction=98, max_hbm=88, cool_timeout=900)
COOL = at.Temps(40, 45, 42)


class Script:
    """Sensors that give a list of readings, then the last one for ever."""
    def __init__(self, *readings):
        self.r = list(readings)

    def read(self):
        return self.r.pop(0) if len(self.r) > 1 else self.r[0]


class Temp(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def path(self, name):
        return os.path.join(self.dir, name)


def tuner(path, target="qwen4", knobs=None, runner=None, sensors=None, base=None, budget_s=1e9, profile="decode", has_hash=True, **mock):
    clock = at.FakeClock()
    sensors = sensors or at.FakeSensors(clock)
    runner = runner or at.MockRunner(target, clock, sensors if isinstance(sensors, at.FakeSensors) else None, **mock)
    cfg = argparse.Namespace(target=target, profile=profile, base=base or {}, cmd=["g9-gen", "m.gguf"], prompt="p.txt", n=400, ctx=16384,
                             pp=8192, timeout=100, budget_s=budget_s, min_gain=0.01, min_quads=2, max_quads=4, dry=True,
                             has_hash=has_hash, ident={"binary": "abc"})
    log = at.Log(path)
    t = at.Tuner(cfg, runner, at.Guard(sensors, LIM, clock), clock, log, knobs or [at.Knob("G9_X", 1)], say=lambda s: None)
    t.closed = log.close
    return t


def go(path, **kw):
    t = tuner(path, **kw)
    t.code = t.run()
    t.closed()
    return t


class Statistics(unittest.TestCase):
    def test_linear_drift_cancels_in_a_quad(self):
        for order in ("ABBA", "BAAB"):
            for drift in (-0.05, 0.02):
                rates = {"A": [], "B": []}
                for i, x in enumerate(order):
                    rates[x].append(100 * math.exp(drift * i + (0.03 if x == "B" else 0)))
                self.assertAlmostEqual(at.quad_effect(rates["A"], rates["B"]), 0.03, places=12)

    def test_plain_a_then_b_would_not_cancel_it(self):
        r = [100 * math.exp(-0.01 * i) for i in range(4)]
        self.assertAlmostEqual(at.quad_effect([r[0], r[3]], [r[1], r[2]]), 0)
        self.assertLess(at.quad_effect([r[0], r[1]], [r[2], r[3]]), -0.019)

    def test_a_quad_needs_four_real_rates(self):
        for a, b in (([1], [1, 1]), ([0, 1], [1, 1])):
            with self.assertRaises(ValueError):
                at.quad_effect(a, b)

    def test_decisions(self):
        for effects, want in (
                ([], "more"), ([0.05], "more"), ([0.05, 0.05], "win"), ([-0.02], "no-gain"),
                ([0.012, 0.012], "more"),                      # above the minimum, not yet above the noise
                ([0.012] * 3, "win"), ([0.004] * 4, "no-gain"),   # real, but less than the minimum gain
                ([0.08, -0.04, 0.09, -0.05], "unclear"), ([0.0, 0.0, 0.0], "no-gain")):
            self.assertEqual(at.decide(effects).verdict, want, effects)

    def test_two_quads_that_agree_by_luck_do_not_shrink_the_bounds_to_nothing(self):
        d = at.decide([0.02, 0.02])
        self.assertLess(d.lo, 0)
        self.assertEqual(d.verdict, "more")

    def test_noise_alone_rarely_wins(self):
        rng, wins = random.Random(1), 0
        for _ in range(2000):
            e = []
            while at.decide(e).verdict == "more":
                e.append(rng.gauss(0, 0.01))
            wins += at.decide(e).verdict == "win"
        self.assertLess(wins / 2000, 0.05)


class Output(unittest.TestCase):
    def test_gen_line(self):
        n, r = at.parse_gen("\n\nprefill 4000 tokens 2.00 s (2000.0 tok/s)   decode 400 tokens 20.11 s (19.9 tok/s)\n")
        self.assertEqual(n, 400)
        self.assertAlmostEqual(r, 400 / 20.11)   # the seconds were rounded less than the 19.9
        self.assertIsNone(at.parse_gen("decode"))
        self.assertIsNone(at.parse_gen("prefill 9 tokens 1.00 s (9.0 tok/s)   decode 0 tokens 0.00 s (nan tok/s)"))
        self.assertIsNone(at.parse_gen("prefill 9 tokens 1.00 s (9.0 tok/s)   decode 0 tokens 0.00 s (0.0 tok/s)"))

    def test_rate_of_a_short_run_uses_the_printed_rate(self):
        self.assertEqual(at.rate("40", "0.09", "431.2"), 431.2)

    def test_pp_lines_of_the_four_engines(self):
        qwen = "".join("pp8192 @ depth 0 run %d: %.3f s (%.1f tok/s)\n" % (i, 8192 / v, v) for i, v in enumerate((500, 1000, 1000)))
        self.assertAlmostEqual(at.parse_pp(qwen), 1000, places=0)   # run 0 warms up
        self.assertAlmostEqual(at.parse_pp("pp 2048 run 0: 9.00 s (227.6 tok/s)\npp 2048 run 1: 6.00 s (341.3 tok/s)\n"), 341.3, places=1)
        self.assertAlmostEqual(at.parse_pp("pp 2048: 4.00 s (512.0 tok/s)\npp 2048: 4.00 s (512.0 tok/s)\n"), 512, places=0)   # Glimmer
        self.assertIsNone(at.parse_pp("pp 2048 run 0: 9.00 s (227.6 tok/s)\n"))

    def test_check_n_of_both_engines(self):
        self.assertEqual(at.parse_check_n("check-n: 0 of 644 columns differ from decode() (max |diff| 0) -> PASS"), (0, 644))
        self.assertEqual(at.parse_check_n("column  0: bit-identical\ncheck-n: 2 of 24 columns differ\n"), (2, 24))
        self.assertIsNone(at.parse_check_n("g9-gen: --check-n needs a prompt"))


class Parity(Temp):
    KNOB = [at.Knob("G9_X", 1)]

    def test_a_faster_right_candidate_is_accepted_and_confirmed(self):
        t = go(self.path("l"), effects={"G9_X=1": 0.05})
        self.assertEqual((t.code, t.best, t.confirmed), (0, {"G9_X": "1"}, True))
        self.assertAlmostEqual(t.confirm["gain"], 5.1, delta=0.5)
        self.assertIn("\n# export G9_X=1", at.env_file(t))   # a dry run exports nothing live
        t.c.dry = False
        self.assertIn("\nexport G9_X=1", at.env_file(t))

    def test_faster_but_check_n_differs_is_rejected(self):
        for target in ("qwen4", "glimmer"):   # the reply text is the same in both: only the logits moved
            t = go(self.path(target), target=target, has_hash=False, effects={"G9_X=1": 0.3}, wrong=["G9_X=1"])
            self.assertEqual((t.best, t.trials[0]["verdict"]), ({}, "wrong"))
            self.assertIn("check-n: 3 of 24", t.trials[0]["reason"])
            self.assertNotIn("export G9_X", at.env_file(t))

    def _patched(self, edit, target="qwen4", **kw):
        """A mock whose output for candidate runs goes through edit(cmd, Run)."""
        t = tuner(self.path("p"), target=target, effects={"G9_X=1": 0.3}, **kw)
        real = t.runner.run
        t.runner.run = lambda cmd, env, *a: edit(cmd, real(cmd, env, *a)) if env.get("G9_X") else real(cmd, env, *a)
        t.code = t.run()
        t.closed()
        return t.trials[0]

    def test_self_consistent_but_other_logits_are_rejected_by_the_hash(self):
        rec = self._patched(lambda cmd, r: r._replace(out=r.out.replace("0000000000000abc", "0000000000000def")))
        self.assertEqual(rec["verdict"], "wrong")
        self.assertIn("logit hash", rec["reason"])

    def test_a_check_that_checked_nothing_fails(self):
        for old, new in (("of 24 columns", "of 0 columns"), ("check-n: 0 of", "check-n: ? of"), ("decode logits: 24 rows", "decode logits: 0 rows"),
                         ("decode logits", "")):
            rec = self._patched(lambda cmd, r: r._replace(out=r.out.replace(old, new)))
            os.unlink(self.path("p"))
            self.assertEqual(rec["verdict"], "wrong", old)

    def test_another_reply_is_rejected_at_the_first_run(self):
        t = go(self.path("l"), target="nemochonk", effects={"G9_X=1": 0.3}, wrong=["G9_X=1"])
        self.assertEqual((t.best, t.trials[0]["verdict"], t.trials[0]["quads"]), ({}, "wrong", 0))
        self.assertEqual(sum("G9_X" in e for _, e in t.runner.calls), 1)

    def test_nemochonk_is_never_asked_for_check_n(self):
        t = go(self.path("l"), target="nemochonk", effects={"G9_X=1": 0.05})
        self.assertTrue(t.confirmed)
        self.assertFalse(any("--check-n" in c for c, _ in t.runner.calls))

    def test_prefill_profile_still_checks_the_reply(self):
        t = go(self.path("l"), target="nemochonk", profile="prefill", effects={"G9_X=1": 0.3}, wrong=["G9_X=1"])
        self.assertEqual((t.best, t.trials[0]["verdict"]), ({}, "wrong"))

    def test_crash_and_timeout_reject_the_candidate_only(self):
        t = go(self.path("l"), knobs=[at.Knob("G9_X", 1, 2)], effects={"G9_X=2": 0.05}, crash=["G9_X=1"])
        self.assertEqual([r["verdict"] for r in t.trials], ["crash", "win", "win"])
        self.assertEqual(self._patched(lambda cmd, r: at.Run(None, "", ""))["verdict"], "timeout")

    def test_bad_starting_settings_stop_the_tuner(self):
        for mock in (dict(wrong=["G9_B=1"]), dict(crash=["G9_B=1"])):
            t = go(self.path("l"), base={"G9_B": "1"}, **mock)
            self.assertEqual((t.code, t.trials), (at.EXIT_BASELINE, []))

    def test_a_reply_that_does_not_repeat_stops_the_tuner(self):
        t = tuner(self.path("l"))
        real, n = t.runner.run, iter(range(99))
        t.runner.run = lambda *a: real(*a)._replace(out="reply %d" % next(n))
        self.assertEqual(t.run(), at.EXIT_BASELINE)
        t.closed()

    def test_a_win_that_does_not_repeat_is_not_exported(self):
        t = tuner(self.path("l"), effects={"G9_X=1": 0.05})
        real = t.trial

        def trial(kind, *a, **k):
            if kind == "confirm":
                t.runner.effects = {}
            return real(kind, *a, **k)
        t.trial = trial
        t.run()
        t.closed()
        t.c.dry = False
        self.assertEqual((t.best, t.confirmed), ({"G9_X": "1"}, False))
        self.assertIn("Not confirmed", at.summary(t))
        self.assertNotIn("\nexport", at.env_file(t))


class Thermal(Temp):
    def guard(self, *readings, **lim):
        self.clock = at.FakeClock()
        return at.Guard(Script(*readings), LIM._replace(**lim), self.clock)

    def test_cool_cards_start_at_once(self):
        self.assertEqual(self.guard(COOL).wait_ready(), (COOL, 0))

    def test_at_the_threshold_it_cools_past_the_hysteresis(self):
        for hot in (at.Temps(45, 60, 82), at.Temps(45, 92, 60)):
            _, waited = self.guard(hot, at.Temps(45, 85, 75), at.Temps(45, 84, 74)).wait_ready()
            self.assertEqual(waited, 4)   # 85 / 75 is under the threshold, but not by 8 C
        self.assertEqual(self.guard(at.Temps(45, 91, 81)).wait_ready()[1], 0)

    def test_it_waits_for_the_start_edge(self):
        self.assertEqual(self.guard(at.Temps(50, 55, 52), at.Temps(49, 55, 52)).wait_ready()[1], 2)
        self.assertEqual(self.guard(at.Temps(70, 75, 72), start_edge=0).wait_ready()[1], 0)

    def test_emergency_limits_abort(self):
        for t in (at.Temps(80, 81, 60), at.Temps(60, 98, 60), at.Temps(60, 70, 88)):
            with self.assertRaises(at.ThermalAbort):
                self.guard(t).sample()

    def test_cards_that_do_not_cool_abort(self):
        with self.assertRaises(at.ThermalAbort):
            self.guard(at.Temps(60, 65, 62), cool_timeout=60).wait_ready()
        self.assertEqual(self.clock.time(), 60)

    def test_an_unreadable_sensor_is_too_hot_after_three_reads(self):
        self.assertEqual(self.guard(None, None, COOL).wait_ready()[0], COOL)
        with self.assertRaises(at.ThermalAbort):
            self.guard(None).wait_ready()

    def test_the_tuner_stops_with_99_and_keeps_the_candidate_for_the_next_session(self):
        t = tuner(self.path("l"), effects={"G9_X=1": 0.05})
        real = t.runner.run

        def run(cmd, env, *a):
            if env.get("G9_X"):
                t.guard.sensors = Script(at.Temps(70, 99, 70))
                t.guard.sample()
            return real(cmd, env, *a)
        t.runner.run = run
        self.assertEqual(t.run(), at.EXIT_THERMAL)
        t.closed()
        self.assertIn("emergency", at.summary(t))
        self.assertTrue(go(self.path("l"), effects={"G9_X=1": 0.05}).confirmed)

    def card(self, i, temps, dev="0x6861", name="amdgpu"):
        h = os.path.join(self.dir, "hwmon%d" % i)
        os.makedirs(os.path.join(h, "device"))
        for f, v in [("name", name), (os.path.join("device", "device"), dev)] + [("temp%d_input" % (n + 1), v) for n, v in enumerate(temps)]:
            with open(os.path.join(h, f), "w") as o:
                o.write("%s\n" % v)

    def test_hwmon_reads_the_hottest_mi25_only(self):
        self.card(0, (99000, 99000, 99000), name="coretemp")
        self.card(1, (99000, 99000, 99000), dev="0x73bf")   # another AMD card
        self.card(2, (40000, 61500, 50000))
        self.card(3, (45000, 55000, 52000), dev="0x6860")
        h = at.Hwmon(self.dir)
        self.assertEqual((len(h.cards), h.read()), (2, at.Temps(45, 61.5, 52)))
        for bad in ("", "-1000", "0", "x"):   # one bad sensor is no reading, not a cool card
            with open(os.path.join(self.dir, "hwmon3", "temp3_input"), "w") as o:
                o.write(bad)
            self.assertIsNone(h.read(), bad)
        self.assertEqual(at.Hwmon(self.path("none")).cards, [])


class Resume(Temp):
    KNOBS = [at.Knob("G9_X", 1), at.Knob("G9_Y", 1), at.Knob("G9_Z", 1)]
    FX = {"G9_X=1": 0.05, "G9_Z=1": 0.04}

    def test_a_finished_session_is_not_measured_again(self):
        a = go(self.path("l"), knobs=self.KNOBS, effects=self.FX)
        b = go(self.path("l"), knobs=self.KNOBS, effects=self.FX)
        self.assertEqual((a.best, len(b.runner.calls)), (b.best, 3))   # its own reference: two replies and a check-n
        self.assertEqual([r["verdict"] for r in a.trials], [r["verdict"] for r in b.trials])
        self.assertTrue(b.confirmed)

    def test_the_budget_stops_the_search_and_the_next_session_goes_on(self):
        a = go(self.path("l"), knobs=self.KNOBS, effects=self.FX, budget_s=1500)
        self.assertEqual((a.code, a.status), (0, "stopped at the time budget"))
        self.assertLess(len(a.trials), 4)
        b = go(self.path("l"), knobs=self.KNOBS, effects=self.FX)
        self.assertEqual((b.best, b.confirmed), ({"G9_X": "1", "G9_Z": "1"}, True))

    def interrupt(self, after):
        t = tuner(self.path("l"), effects={"G9_X=1": 0.05})
        real = t.runner.run

        def run(*a):
            if len(t.runner.calls) == after:
                raise KeyboardInterrupt
            return real(*a)
        t.runner.run = run
        return t

    def test_whole_quads_are_kept_and_half_ones_are_not(self):
        t = self.interrupt(3 + 4 + 2)   # the reference, a quad, half a quad
        self.assertEqual(t.run(), at.EXIT_INT)
        t.closed()
        b = go(self.path("l"), effects={"G9_X=1": 0.05})
        self.assertTrue(b.confirmed)
        whole = go(self.path("other"), effects={"G9_X=1": 0.05})
        self.assertEqual(len(b.runner.calls), len(whole.runner.calls) - 4)

    def test_a_candidate_that_took_the_host_down_is_not_tried_again(self):
        t = self.interrupt(3 + 4 + 2)
        t.run()
        t.closed()
        with open(self.path("l")) as f:
            lines = f.readlines()
        self.assertEqual(json.loads(lines[-1])["t"], "end")
        with open(self.path("l"), "w") as f:
            f.writelines(lines[:-1])   # the host died: no orderly end
        b = go(self.path("l"), effects={"G9_X=1": 0.05})
        self.assertEqual((b.trials[0]["verdict"], b.best, len(b.runner.calls)), ("unclean", {}, 3))

    def test_a_gpu_fault_stops_the_tuner_and_is_on_record(self):
        t = tuner(self.path("l"))
        real = t.runner.run

        def run(cmd, env, *a):
            if env.get("G9_X"):
                raise at.GpuFault("2 GPU or IOMMU errors in the kernel log")
            return real(cmd, env, *a)
        t.runner.run = run
        self.assertEqual(t.run(), at.EXIT_GPU)
        t.closed()
        b = go(self.path("l"), effects={"G9_X=1": 0.05})
        self.assertEqual((b.trials[0]["verdict"], len(b.runner.calls)), ("gpu-fault", 3))

    def test_a_torn_last_line_is_skipped_and_not_glued_to_the_next(self):
        go(self.path("l"), effects=self.FX)
        with open(self.path("l"), "a") as f:
            f.write('{"t": "trial", "key": "to')
        self.assertEqual(len(go(self.path("l"), effects=self.FX).runner.calls), 3)
        with open(self.path("l")) as f:
            bad = [x for x in f.read().splitlines() if not x.endswith("}")]
        self.assertEqual(bad, ['{"t": "trial", "key": "to'])

    def test_another_binary_shares_nothing(self):
        go(self.path("l"), effects=self.FX)
        t = tuner(self.path("l"), effects=self.FX)
        t.c.ident = {"binary": "other"}
        t2 = at.Tuner(t.c, t.runner, t.guard, t.clock, t.log, t.knobs, say=lambda s: None)
        self.assertEqual((t2.done, t2.quads), ({}, {}))
        t.closed()


class Knobs(Temp):
    def test_probe_wants_the_whole_name(self):
        with open(self.path("b"), "wb") as f:
            f.write(b"\x7fELF\0G9_R17_KV\0G9_R19_CAPS\0G9_X")
        self.assertEqual(at.binary_has(self.path("b"), ["G9_R17_KV", "G9_R17", "G9_R19_CAP", "G9_X"]), {"G9_R17_KV"})

    def test_absent_one_card_fixed_and_off_profile_switches_are_skipped(self):
        split = at.TARGETS["qwen4"]["split"]
        use, skip = at.plan_knobs("qwen4", {**split, "G9_TS_G": "512"}, {"G9_RS_P2P", "G9_R8_FUSE", "G9_TS_G", "G9_TS_F16"}, None, "decode")
        self.assertEqual([k.name for k in use], ["G9_RS_P2P", "--mtp"])
        why = dict(skip)
        self.assertEqual((why["G9_R17_KV"], why["G9_R8_FUSE"], why["G9_TS_G"], why["G9_TS_F16"]), (
            "not in this binary", "one-card path, closed on a split", "fixed by --set", "does not act on the decode profile"))
        self.assertIn("G9_R8_FUSE", [k.name for k in at.plan_knobs("qwen4", {}, {"G9_R8_FUSE"})[0]])
        with self.assertRaises(at.UsageError):
            at.plan_knobs("qwen4", {}, None, ["G9_NOPE"])

    def test_dependent_and_exclusive_switches(self):
        knobs = [at.Knob("G9_R12_DOWN", 1, needs=("G9_R11_PACK",)), at.Knob("G9_R5_ROUTER", 1), at.Knob("G9_R6_HC", 1)]
        t = tuner(self.path("l"), knobs=knobs, base={"G9_R5_ROUTER": "0"})
        self.assertEqual(list(t.candidates()), [{"G9_R5_ROUTER": "1"}, {"G9_R6_HC": "1"}])
        self.assertIn("G9_R12_DOWN", dict(t.skipped))
        t.best = {"G9_R5_ROUTER": "1"}
        self.assertEqual(list(t.candidates()), [])
        t.closed()

    def test_every_target_has_the_switches_of_this_tree(self):
        """A switch of the table that no source file reads is either upstream's (the R12+ ones) or a typo."""
        src = []
        for top in ("src", "tools"):
            for d, _, files in os.walk(os.path.join(at.ROOT, top)):
                for f in files:
                    if f.endswith((".cpp", ".h", ".hip", ".inc")):
                        with open(os.path.join(d, f), encoding="utf-8", errors="ignore") as o:
                            src.append(o.read())
        text = "\n".join(src)
        for name, t in at.TARGETS.items():
            for k in t["knobs"]:
                if not k.name.startswith(("--", "G9_R1", "G9_R2")) or k.name == "G9_R11_PACK":
                    self.assertIn('"%s"' % k.name, text, name)
                elif k.name.startswith("--"):
                    self.assertIn('a == "%s"' % k.name, text, name)


FAKE = r'''# a g9-gen for the tests
import os, sys, time
a = sys.argv
if os.environ.get("G9_HANG"): time.sleep(60)
fast = 1.2 if os.environ.get("G9_RS_P2P") == "1" else 1.0
assert "G9_LEAK" not in os.environ
if "--check-n" in a: print("check-n: 0 of 24 columns differ from decode() (max |diff| 0) -> PASS")
else:
    print("the reply")
    sys.stderr.write("\n\nprefill 9 tokens 1.00 s (9.0 tok/s)   decode 400 tokens %.2f s (%.1f tok/s)\n" % (4 / fast, 100 * fast))
'''


class RealProcess(Temp):
    def setUp(self):
        super().setUp()
        self.exe, self.prog = self.path("fake.py"), self.path("g9-gen")
        with open(self.exe, "w", newline="\n") as f:
            f.write(FAKE)
        with open(self.prog, "wb") as f:   # the probe looks for whole C strings
            f.write(b'#!/bin/sh\nexec "%s" "%s" "$@"\n# G9_RS_P2P\0\n' % (sys.executable.encode(), self.exe.encode()))
        os.chmod(self.prog, os.stat(self.prog).st_mode | stat.S_IXUSR)

    def runner(self, **kw):
        r = at.RealRunner(lock=self.path("lock"), **kw)
        r.klog = []   # not this machine's kernel log
        return r

    def test_output_exit_code_and_clean_environment(self):
        os.environ["G9_LEAK"] = "1"
        self.addCleanup(os.environ.pop, "G9_LEAK")
        g = at.Guard(Script(COOL), LIM, time)
        r = self.runner().run([sys.executable, self.exe], {"G9_RS_P2P": "1"}, 30, g)
        self.assertEqual((r.rc, r.out.strip()), (0, "the reply"))
        self.assertAlmostEqual(at.parse_gen(r.err)[1], 120, delta=1)
        self.assertEqual(self.runner().run([sys.executable, "-c", "raise SystemExit(7)"], {}, 30, g).rc, 7)

    def test_a_hot_card_kills_the_run(self):
        t0 = time.monotonic()
        stop = "%s -c \"open(r'%s', 'w')\"" % (sys.executable, self.path("stopped"))
        with self.assertRaises(at.ThermalAbort):
            self.runner(on_stop=stop).run([sys.executable, self.exe], {"G9_HANG": "1"}, 60, at.Guard(Script(COOL, at.Temps(60, 99, 70)), LIM, time))
        self.assertLess(time.monotonic() - t0, 20)
        self.assertTrue(os.path.exists(self.path("stopped")))

    def test_a_hang_times_out(self):
        self.assertIsNone(self.runner().run([sys.executable, self.exe], {"G9_HANG": "1"}, 1, at.Guard(Script(COOL), LIM, time)).rc)

    def test_the_launcher_carries_the_settings(self):
        r = self.runner(launcher="%s -c 'import sys; print(sys.argv[1:])' {env} image" % sys.executable.replace("\\", "/"))
        got = r.run(["g9-gen", "m"], {"G9_A": "0,1"}, 30, at.Guard(Script(COOL), LIM, time)).out.strip()
        self.assertEqual(got, "['-e', 'G9_A=0,1', 'image', 'g9-gen', 'm']")
        with self.assertRaises(at.UsageError):
            at.RealRunner("docker run image")

    def test_kernel_log_errors_stop_it(self):
        r = self.runner()
        r.klog = ["dmesg"]
        r._lines = lambda cmd: ["amdgpu: [gfxhub] page fault (src_id:0)", "usb 1-1: new device", "amdgpu: ring comp_1.0.0 timeout"]
        with self.assertRaises(at.GpuFault):
            r.run([sys.executable, self.exe], {}, 30, at.Guard(Script(COOL), LIM, time))

    @unittest.skipUnless(os.name == "posix", "runs a script by its #! line")
    def test_main_on_a_program_and_a_sensor_tree(self):
        for i in (1, 2):
            h = self.path("hwmon%d/device" % i)
            os.makedirs(h)
            for f, v in (("../name", "amdgpu"), ("device", "0x6861"), ("../temp1_input", "40000"), ("../temp2_input", "45000"), ("../temp3_input", "42000")):
                with open(os.path.join(h, f), "w") as o:
                    o.write(v)
        self.assertEqual(self.main_real("--knobs", "G9_RS_P2P"), 0)
        with open(self.path("r.env")) as f:
            self.assertIn("\nexport G9_RS_P2P=1\n", f.read())

    def main_real(self, *args):
        old = os.environ.get("HWMON_ROOT")
        os.environ["HWMON_ROOT"] = self.dir
        try:
            with contextlib.redirect_stdout(io.StringIO()), unittest.mock.patch.object(at.RealRunner, "kernel_errors", lambda *a: 0):
                return at.main(["--model", "qwen4", "--binary", self.prog, "--gguf", self.exe, "--log", self.path("r.jsonl"), *args])
        finally:
            os.environ.pop("HWMON_ROOT") if old is None else os.environ.update(HWMON_ROOT=old)

    def test_no_sensors_no_run(self):
        self.assertEqual(self.main_real(), at.EXIT_USAGE)
        self.assertFalse(os.path.exists(self.path("r.jsonl")))


class DryRun(Temp):
    def main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = at.main(list(args))
        return code, out.getvalue()

    def test_every_target_and_profile_end_to_end(self):
        for m in at.TARGETS:
            for p in at.PROFILES:
                with self.subTest(m=m, p=p):
                    log = self.path("%s-%s.jsonl" % (m, p))
                    code, out = self.main("--model", m, "--profile", p, "--dry-run", "--log", log)
                    self.assertEqual(code, 0, out)
                    with open(log) as f:
                        recs = [json.loads(x) for x in f]
                    self.assertTrue(all(r["dry_run"] for r in recs))
                    verdicts = {r["verdict"] for r in recs if r["t"] == "trial"}
                    self.assertTrue({"win", "wrong"} <= verdicts, verdicts)
                    with open(log[:-6] + ".md") as f:
                        md = f.read()
                    self.assertIn("SIMULATED", md)
                    self.assertIn("Confirmed", md)
                    with open(log[:-6] + ".env") as f:
                        self.assertTrue(all(x.startswith("#") for x in f.read().splitlines()))

    def test_the_same_command_resumes(self):
        args = ("--model", "glimmer", "--dry-run", "--log", self.path("r.jsonl"))
        self.main(*args)
        with open(self.path("r.jsonl")) as f:
            n = f.read().count('"t": "quad"')
        self.main(*args)
        with open(self.path("r.jsonl")) as f:
            self.assertEqual(f.read().count('"t": "quad"'), n)

    def test_usage_errors(self):
        for args in (["--model", "qwen4"], ["--model", "gpt"], ["--model", "qwen4", "--dry-run", "--max-hbm", "80"],
                     ["--model", "qwen4", "--dry-run", "--set", "PATH=x"], ["--model", "nemochonk", "--dry-run", "--draft", "d"],
                     ["--model", "qwen4", "--dry-run", "--log", "x.md"]):
            with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
                at.main(args)
            self.assertEqual(e.exception.code, 2, args)

    def test_sigterm_handler_is_put_back(self):
        old = signal.getsignal(signal.SIGTERM)
        self.main("--model", "nemochonk", "--dry-run", "--log", self.path("s.jsonl"))
        self.assertEqual(signal.getsignal(signal.SIGTERM), old)


if __name__ == "__main__":
    unittest.main()

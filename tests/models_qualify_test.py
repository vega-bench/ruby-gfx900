#!/usr/bin/env python3
"""Portable qualification regression tests for the Cascade-3 / NemoChonk gate.

Self-contained. Standard library only, and every input is generated privately under a temporary
directory by this file. It reads no fixture from a repository tree and no agent scratch path, so
it runs from a clean checkout at any working directory and leaves nothing behind.

    python -m unittest -v models_qualify_test

The module under test is tests/models_qualify.py, loaded by path from this file's own
directory. Bytecode writing is suppressed around that load so no __pycache__ lands beside the
module.

Every PASS below is on synthetic evidence: digests are sha256 of a labelled test string, byte
counts and rates are test values. None of it is release evidence.

Scenario map:
  M0  stdlib-only imports; usage refusals; the trusted pin is required before any grading
  M1  identity: manifest/pin three-way match, sidecar row, every mismatch and BLOCKED vector
  M2  kld: family default thresholds, mean/top1/positions/reference_engine fail-closed bounds
  M3  perf: rate agreement bands, bool-as-number refusals, vram containment
  M4  longctx: ceiling, prompt bound, parity and finite-logit booleans
  M5  server: five acceptance booleans, paired prefix timings, speedup agreement
  M6  sidecar: pinned sidecar binding, matched==total, exercised rejections, cascade3 non-applicability
  M7  aggregates: --check all PASSes only when every selected check PASSed; missing evidence blocks
  M8  --scan-pin-inventory: read-only inventory, pin verification, and its failure reporting
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
GATE_PATH = os.path.join(HERE, "models_qualify.py")

CASCADE = "cascade3"
NEMO = "nemochonk"
C3_VAR = "LayerFit-Q2_0"
C3_FILE = "nemotron-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf"
C3_BYTES = 9_000_000_000
C3_SHA = hashlib.sha256(b"model qualification synthetic fixture cascade3 LayerFit-Q2_0").hexdigest()
C3_ALT_VAR = "IQ4_NL"
C3_ALT_FILE = "nemotron-Cascade-3-30B-A3B-IQ4_NL.gguf"
C3_ALT_BYTES = 18_000_000_000
C3_ALT_SHA = hashlib.sha256(b"model qualification synthetic fixture cascade3 IQ4_NL").hexdigest()
NEMO_VAR = "UD-IQ2_XXS"
NEMO_FILE = "NemoChonk-Nano-95B-A7B-UD-IQ2_XXS.gguf"
NEMO_BYTES = 31_000_000_000
NEMO_SHA = hashlib.sha256(b"model qualification synthetic fixture nemochonk UD-IQ2_XXS").hexdigest()
SC_VAR = "mtp-Q8_0"
SC_FILE = "NemoChonk-Nano-95B-A7B-mtp-Q8_0.gguf"
SC_BYTES = 1_500_000_000
SC_SHA = hashlib.sha256(b"model qualification synthetic fixture sidecar mtp-Q8_0").hexdigest()

Q = None


def setUpModule():
    global Q
    spec = importlib.util.spec_from_file_location("models_qualify_under_test", GATE_PATH)
    Q = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(Q)
    finally:
        sys.dont_write_bytecode = saved


def _write(path, text):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _write_json(path, obj):
    _write(path, json.dumps(obj, indent=2))


def _tsv(variant, fn, nbytes, sha):
    return "%s\t%s\t%s\t%s\n" % (variant, fn, nbytes, sha)


def ok_obs(variant, sha, sidecar_sha=None, **over):
    """A base observation document bound to one variant: explicit synthetic=false, the variant's
    name and its pinned digest, plus the pinned sidecar digest when a sidecar is in play."""
    obs = {"variant": variant, "synthetic": False, "target_sha256": sha}
    if sidecar_sha is not None:
        obs["sidecar_sha256"] = sidecar_sha
    obs.update(over)
    return obs


def ok_kld(variant, sha, sidecar_sha=None, **over):
    obs = ok_obs(variant, sha, sidecar_sha, mean_kld=0.0050, top1_agreement=0.95,
                 positions_evaluated=64, reference_engine="llama.cpp-cpu")
    obs.update(over)
    return obs


def ok_perf(variant, sha, sidecar_sha=None, **over):
    obs = ok_obs(variant, sha, sidecar_sha, prefill_tokens=8192, prefill_s=16.0,
                 prefill_tok_s=512.0, decode_tokens=1000, decode_s=10.0, decode_tok_s=100.0,
                 vram_used_gb=20.0, vram_total_gb=31.5)
    obs.update(over)
    return obs


def ok_longctx(variant, sha, sidecar_sha=None, **over):
    obs = ok_obs(variant, sha, sidecar_sha, ctx_ceiling=32768, prompt_tokens=32768,
                 parity_ok=True, finite_logits=True)
    obs.update(over)
    return obs


def ok_server(variant, sha, sidecar_sha=None, **over):
    obs = ok_obs(variant, sha, sidecar_sha, health_ok=True, models_endpoint_ok=True,
                 chat_completions_ok=True, stream_sse_ok=True, greedy_repeat_exact=True)
    obs.update(over)
    return obs


def ok_sidecar(variant, sha, sidecar_sha=None, **over):
    obs = ok_obs(variant, sha, sidecar_sha, greedy_ids_matched=240, greedy_ids_total=240,
                 rejections_exercised=5, no_corrupt_state=True)
    obs.update(over)
    return obs


class Evidence:
    """One private synthetic evidence tree: pin and manifest under a directory name containing
    spaces, so spaced paths are exercised on every run."""

    def __init__(self, root, family=NEMO, variant=NEMO_VAR, vfile=NEMO_FILE,
                 vbytes=NEMO_BYTES, vsha=NEMO_SHA, with_sidecar=True):
        self.root = root
        self.family = family
        self.variant = variant
        self.vsha = vsha
        self.with_sidecar = with_sidecar
        os.makedirs(root, exist_ok=True)
        self.pin = os.path.join(root, "trusted pin.tsv")
        self.manifest = os.path.join(root, "manifest.tsv")
        rows = [(variant, vfile, vbytes, vsha),
                (C3_ALT_VAR, C3_ALT_FILE, C3_ALT_BYTES, C3_ALT_SHA)]
        if with_sidecar:
            rows.append((SC_VAR, SC_FILE, SC_BYTES, SC_SHA))
        text = "# synthetic trusted pin generated by models_qualify_test\n"
        for v, fn, nb, sh in rows:
            text += _tsv(v, fn, nb, sh)
        _write(self.pin, text)
        _write(self.manifest, "# synthetic manifest generated by models_qualify_test\n"
                              + "".join(_tsv(v, fn, nb, sh) for v, fn, nb, sh in rows))

    # -- command line -----------------------------------------------------------

    def argv(self, check=None, scan=None, pin=None, manifest=None, sidecar=False, **obs):
        args = [sys.executable, GATE_PATH]
        if scan is not None:
            args += ["--scan-pin-inventory", scan]
            if pin is not None:
                args += ["--trusted-pin", pin]
            return args
        args += ["--family", self.family, "--variant", self.variant,
                 "--trusted-pin", pin if pin is not None else self.pin]
        if check is not None:
            args += ["--check", check]
        if manifest is not None:
            args += ["--manifest", manifest]
        if sidecar:
            args += ["--sidecar-variant", SC_VAR]
        for key, value in obs.items():
            args += ["--" + key.replace("_", "-"), value]
        return args

    def run(self, cwd=None, **kw):
        return subprocess.run(self.argv(**kw), capture_output=True, text=True, cwd=cwd)

    def obs_file(self, name, obj):
        path = os.path.join(self.root, name)
        _write_json(path, obj)
        return path


class GateCase(unittest.TestCase):
    """Base class: one private tree per test, removed afterwards, nothing persistent."""

    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="models-qualify-")
        self.root = os.path.join(self.base, "evidence dir with spaces")
        os.makedirs(self.root)
        self._cwd = os.getcwd()

    def tearDown(self):
        os.chdir(self._cwd)
        shutil.rmtree(self.base, ignore_errors=True)

    def tree(self, **kw):
        return Evidence(self.root, **kw)

    def elsewhere(self):
        path = os.path.join(self.base, "elsewhere cwd")
        os.makedirs(path, exist_ok=True)
        return path

    def pins(self, ev, path=None):
        pins, _ = Q.pin_rows(path or ev.pin)
        return pins

    def man(self, ev):
        manifest, _ = Q.manifest_rows(ev.manifest)
        return manifest

    @staticmethod
    def verdicts(stdout):
        out = []
        for line in stdout.splitlines():
            token = line.partition(" ")[0]
            if token in ("PASS", "FAIL", "BLOCKED"):
                out.append(line)
        return out


class TestM0UsageAndStdlib(GateCase):
    def test_only_standard_library_is_imported(self):
        with open(GATE_PATH, encoding="utf-8") as fh:
            src = fh.read()
        names = set()
        for line in src.splitlines():
            if line.startswith("import ") or line.startswith("from "):
                names.add(line.split()[1].split(".")[0])
        self.assertTrue(names, "no import found; the scan is not working")
        stdlib = getattr(sys, "stdlib_module_names", None)
        self.assertIsNotNone(stdlib, "sys.stdlib_module_names needs Python 3.10+")
        for name in sorted(names):
            with self.subTest(module=name):
                self.assertIn(name, stdlib)

    def test_usage_refusals_name_the_missing_flags(self):
        ev = self.tree()
        base = ev.argv(check="identity")
        for label, drop in (("no family", ("--family", ev.family)),
                            ("no variant", ("--variant", ev.variant)),
                            ("no trusted-pin", ("--trusted-pin", ev.pin))):
            with self.subTest(case=label):
                args = list(base)
                i = args.index(drop[0])
                del args[i:i + 2]
                proc = subprocess.run(args, capture_output=True, text=True, cwd=self.elsewhere())
                self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
                self.assertIn("FAIL usage", proc.stdout)
                self.assertIn(drop[0], proc.stdout)
                self.assertNotIn("PASS", proc.stdout)

    def test_bad_overrides_are_refused_before_any_check_runs(self):
        ev = self.tree()
        obs = ev.obs_file("kld.json", ok_kld(ev.variant, ev.vsha))
        for label, flag, value in (("max-kld zero", "--max-kld", "0"),
                                   ("max-kld negative", "--max-kld", "-1"),
                                   ("min-top1 over one", "--min-top1", "1.5")):
            with self.subTest(case=label):
                args = ev.argv(check="kld", kld_obs=obs)
                args += [flag, value]
                proc = subprocess.run(args, capture_output=True, text=True, cwd=self.elsewhere())
                self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
                self.assertIn("FAIL usage", proc.stdout)

    def test_trusted_pin_refusal_blocks_everything_before_grading(self):
        """A malformed pin loads to nothing; the gate refuses all grading and never PASSes."""
        ev = self.tree()
        bad = os.path.join(self.root, "bad pin.tsv")
        _write(bad, _tsv(ev.variant, "x.gguf", "not-a-number", ev.vsha))
        proc = ev.run(cwd=self.elsewhere(), check="all", pin=bad,
                      manifest=ev.manifest,
                      kld_obs=ev.obs_file("kld.json", ok_kld(ev.variant, ev.vsha, SC_SHA)),
                      perf_obs=ev.obs_file("perf.json", ok_perf(ev.variant, ev.vsha, SC_SHA)),
                      longctx_obs=ev.obs_file("lctx.json", ok_longctx(ev.variant, ev.vsha, SC_SHA)),
                      server_obs=ev.obs_file("srv.json", ok_server(ev.variant, ev.vsha, SC_SHA)),
                      sidecar_obs=ev.obs_file("sc.json", ok_sidecar(ev.variant, ev.vsha, SC_SHA)),
                      sidecar=True)
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("BLOCKED all: trusted pin refused", proc.stdout)
        self.assertNotIn("PASS", proc.stdout)


class TestM1Identity(GateCase):
    def test_identity_passes_on_exact_match_and_names_the_sidecar(self):
        ev = self.tree()
        proc = ev.run(cwd=self.elsewhere(), check="identity", manifest=ev.manifest, sidecar=True)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("PASS identity", proc.stdout)
        self.assertIn("sidecar " + SC_VAR, proc.stdout)

    def test_identity_without_manifest_fails_naming_the_flag(self):
        ev = self.tree()
        proc = ev.run(cwd=self.elsewhere(), check="identity")
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("FAIL identity", proc.stdout)
        self.assertIn("--manifest", proc.stdout)

    def test_every_manifest_mismatch_fails_with_the_field(self):
        ev = self.tree()
        faults = {
            "file": (_tsv(ev.variant, "renamed.gguf", NEMO_BYTES, NEMO_SHA), "manifest file"),
            "bytes": (_tsv(ev.variant, NEMO_FILE, NEMO_BYTES + 1, NEMO_SHA), "manifest bytes"),
            "sha": (_tsv(ev.variant, NEMO_FILE, NEMO_BYTES, C3_SHA), "manifest sha"),
            "pending": (_tsv(ev.variant, NEMO_FILE, NEMO_BYTES, "PENDING-PIN"), "manifest sha"),
            "pending-review": (_tsv(ev.variant, NEMO_FILE, NEMO_BYTES, "PENDING-REVIEW"), "manifest sha"),
        }
        for label, (row, needle) in faults.items():
            with self.subTest(fault=label):
                man = os.path.join(self.root, "manifest-%s.tsv" % label)
                _write(man, "# synthetic\n" + row)
                manifest, m_err = Q.manifest_rows(man)
                self.assertEqual([], m_err)
                if label.startswith("pending"):
                    _, pin_errors = Q.pin_rows(man)
                    self.assertTrue(pin_errors)
                verdict, reason = Q.check_identity(ev.variant, None, manifest, self.pins(ev), m_err)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(ev.variant, reason)
                self.assertIn(needle, reason)

    def test_variant_missing_from_manifest_or_pin(self):
        ev = self.tree()
        man = os.path.join(self.root, "manifest-alt.tsv")
        _write(man, "# no row for the variant\n" + _tsv(C3_ALT_VAR, C3_ALT_FILE, C3_ALT_BYTES, C3_ALT_SHA))
        manifest, m_err = Q.manifest_rows(man)
        verdict, reason = Q.check_identity(ev.variant, None, manifest, self.pins(ev), m_err)
        self.assertEqual("FAIL", verdict)
        self.assertIn("absent from manifest", reason)

        pins, _ = Q.pin_rows(os.path.join(self.root, "absent pin.tsv"))
        verdict2, reason2 = Q.check_identity(ev.variant, None, manifest, pins, [])
        self.assertEqual("BLOCKED", verdict2)
        self.assertIn("no admitted digest", reason2)

    def test_unpinned_sidecar_variant_blocks(self):
        ev = self.tree(with_sidecar=False)
        verdict, reason = Q.check_identity(ev.variant, SC_VAR, self.man(ev), self.pins(ev), [])
        self.assertEqual("BLOCKED", verdict)
        self.assertIn(SC_VAR, reason)
        self.assertIn("no admitted digest", reason)


class TestM2Kld(GateCase):
    def test_kld_family_default_thresholds_are_real(self):
        """mean_kld 0.015 FAILs both families' 0.01 default while 0.005 PASSes."""
        pins = {C3_VAR: (C3_FILE, C3_BYTES, C3_SHA), NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        v3, r3 = Q.check_kld(ok_kld(C3_VAR, C3_SHA, mean_kld=0.015), C3_VAR, pins, None,
                             Q.KLD_MAX_DEFAULT[CASCADE], Q.TOP1_FLOOR_DEFAULT)
        vn, rn = Q.check_kld(ok_kld(NEMO_VAR, NEMO_SHA, mean_kld=0.015), NEMO_VAR, pins, None,
                             Q.KLD_MAX_DEFAULT[NEMO], Q.TOP1_FLOOR_DEFAULT)
        vp, rp = Q.check_kld(ok_kld(NEMO_VAR, NEMO_SHA, mean_kld=0.005), NEMO_VAR, pins, None,
                             Q.KLD_MAX_DEFAULT[NEMO], Q.TOP1_FLOOR_DEFAULT)
        self.assertEqual("FAIL", v3)
        self.assertIn("over max_kld", r3)
        self.assertEqual("FAIL", vn)
        self.assertIn("over max_kld", rn)
        self.assertEqual("PASS", vp, rp)

    def test_kld_override_lifts_the_ceiling_on_the_command_line(self):
        ev = self.tree(family=CASCADE, variant=C3_VAR, vfile=C3_FILE, vbytes=C3_BYTES, vsha=C3_SHA,
                       with_sidecar=False)
        obs = ev.obs_file("kld.json", ok_kld(C3_VAR, C3_SHA, mean_kld=0.03))
        default = ev.run(cwd=self.elsewhere(), check="kld", kld_obs=obs)
        self.assertEqual(1, default.returncode, default.stdout + default.stderr)
        self.assertIn("over max_kld", default.stdout)
        args = ev.argv(check="kld", kld_obs=obs) + ["--max-kld", "0.05"]
        lifted = subprocess.run(args, capture_output=True, text=True, cwd=self.elsewhere())
        self.assertEqual(0, lifted.returncode, lifted.stdout + lifted.stderr)
        self.assertIn("PASS kld", lifted.stdout)

    def test_kld_bounds_fail_closed(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        faults = {
            "negative mean": ({"mean_kld": -0.001}, "mean_kld"),
            "boolean mean": ({"mean_kld": True}, "mean_kld"),
            "string mean": ({"mean_kld": "0.001"}, "mean_kld"),
            "top1 above one": ({"top1_agreement": 1.5}, "top1_agreement"),
            "top1 negative": ({"top1_agreement": -0.1}, "top1_agreement"),
            "top1 below floor": ({"top1_agreement": 0.899}, "below floor"),
            "top1 boolean": ({"top1_agreement": True}, "top1_agreement"),
            "positions seven": ({"positions_evaluated": 7}, "positions_evaluated"),
            "positions boolean": ({"positions_evaluated": True}, "positions_evaluated"),
            "full kld short": ({"full_kld": True, "positions_evaluated": 254}, "at least 255"),
            "full kld string": ({"full_kld": "yes"}, "full_kld"),
            "engine blank": ({"reference_engine": "   "}, "reference_engine"),
            "engine not string": ({"reference_engine": ["llama.cpp-cpu"]}, "reference_engine"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                verdict, reason = Q.check_kld(ok_kld(NEMO_VAR, NEMO_SHA, **over), NEMO_VAR, pins,
                                              None, 0.05, 0.90)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)

    def test_kld_boundaries_pass(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        for label, over in (("mean exactly at max", {"mean_kld": 0.05}),
                            ("top1 exactly at floor", {"top1_agreement": 0.90}),
                            ("positions exactly 8", {"positions_evaluated": 8}),
                            ("full kld at 255", {"full_kld": True, "positions_evaluated": 255}),
                            ("mean exactly zero", {"mean_kld": 0.0})):
            with self.subTest(case=label):
                verdict, reason = Q.check_kld(ok_kld(NEMO_VAR, NEMO_SHA, **over), NEMO_VAR, pins,
                                              None, 0.05, 0.90)
                self.assertEqual("PASS", verdict, reason)

    def test_kld_shared_preflight_vectors(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA), SC_VAR: (SC_FILE, SC_BYTES, SC_SHA)}
        base = ok_kld(NEMO_VAR, NEMO_SHA, SC_SHA)
        verdict, reason = Q.check_kld(None, NEMO_VAR, pins, SC_VAR, 0.05, 0.90)
        self.assertEqual("FAIL", verdict)
        self.assertIn("observations unreadable", reason)
        verdict, reason = Q.check_kld(["list"], NEMO_VAR, pins, SC_VAR, 0.05, 0.90)
        self.assertEqual("FAIL", verdict)
        self.assertIn("want a single JSON object", reason)
        for label, doc in (("synthetic true", dict(base, synthetic=True)),
                           ("synthetic absent", {k: v for k, v in base.items() if k != "synthetic"}),
                           ("synthetic zero", dict(base, synthetic=0)),
                           ("wrong variant", dict(base, variant=C3_VAR)),
                           ("target sha wrong", dict(base, target_sha256=C3_SHA)),
                           ("target sha absent", {k: v for k, v in base.items() if k != "target_sha256"}),
                           ("sidecar sha wrong", dict(base, sidecar_sha256=C3_SHA)),
                           ("sidecar sha absent", {k: v for k, v in base.items() if k != "sidecar_sha256"})):
            with self.subTest(fault=label):
                verdict, reason = Q.check_kld(doc, NEMO_VAR, pins, SC_VAR, 0.05, 0.90)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertNotIn("PASS", verdict)
        blocked, why = Q.check_kld(base, "UNPINNED-VARIANT", pins, SC_VAR, 0.05, 0.90)
        self.assertEqual("BLOCKED", blocked)
        self.assertIn("no admitted digest", why)


class TestM3Perf(GateCase):
    def test_perf_passes_and_refuses_contradictory_or_defective_numbers(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        self.assertEqual("PASS", Q.check_perf(ok_perf(NEMO_VAR, NEMO_SHA), NEMO_VAR, pins, None)[0])
        faults = {
            "prefill rate contradicts": ({"prefill_tok_s": 9999.0}, "contradictory rates"),
            "decode rate contradicts": ({"decode_tok_s": 55.0}, "contradictory rates"),
            "boolean prefill tokens": ({"prefill_tokens": True}, "prefill_tokens"),
            "zero decode seconds": ({"decode_s": 0.0}, "decode_s"),
            "negative decode tokens": ({"decode_tokens": -5}, "decode_tokens"),
            "boolean rate": ({"decode_tok_s": True}, "decode_tok_s invalid"),
            "vram used equals total": ({"vram_used_gb": 31.5}, "not below vram_total_gb"),
            "vram used over total": ({"vram_used_gb": 40.0}, "not below vram_total_gb"),
            "vram total absent": ({"vram_total_gb": None}, "vram_total_gb"),
            "boolean vram": ({"vram_used_gb": True}, "vram_used_gb"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                doc = ok_perf(NEMO_VAR, NEMO_SHA)
                key = list(over)[0]
                if over[key] is None:
                    doc.pop(key)
                else:
                    doc.update(over)
                verdict, reason = Q.check_perf(doc, NEMO_VAR, pins, None)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)

    def test_rate_absent_and_within_band_pass(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        absent = ok_perf(NEMO_VAR, NEMO_SHA)
        absent.pop("prefill_tok_s")
        absent.pop("decode_tok_s")
        self.assertEqual("PASS", Q.check_perf(absent, NEMO_VAR, pins, None)[0])
        band = ok_perf(NEMO_VAR, NEMO_SHA, decode_tok_s=100.0 * 1.004)
        self.assertEqual("PASS", Q.check_perf(band, NEMO_VAR, pins, None)[0],
                         "0.4%% off the derived rate is inside the 0.5%% agreement band")

    def test_perf_zero_denominator_refused_before_division(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        for key in ("prefill_s", "decode_s"):
            with self.subTest(key=key):
                verdict, reason = Q.check_perf(ok_perf(NEMO_VAR, NEMO_SHA, **{key: 0.0}),
                                               NEMO_VAR, pins, None)
                self.assertEqual("FAIL", verdict)
                self.assertIn("zero duration refused before division", reason)


class TestM4Longctx(GateCase):
    def test_longctx_passes_and_bounds(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        self.assertEqual("PASS", Q.check_longctx(ok_longctx(NEMO_VAR, NEMO_SHA), NEMO_VAR, pins, None)[0])
        self.assertEqual("PASS", Q.check_longctx(ok_longctx(NEMO_VAR, NEMO_SHA, ctx_ceiling=8192,
                                                            prompt_tokens=8192),
                                                 NEMO_VAR, pins, None)[0],
                         "the 8192 milestone must pass at exactly its bound")
        faults = {
            "ceiling below milestone": ({"ctx_ceiling": 8191}, "at least 8192"),
            "boolean ceiling": ({"ctx_ceiling": True}, "at least 8192"),
            "prompt past ceiling": ({"prompt_tokens": 32769}, "exceeds the claimed ctx_ceiling"),
            "zero prompt": ({"prompt_tokens": 0}, "prompt_tokens"),
            "parity false": ({"parity_ok": False}, "parity_ok"),
            "parity string": ({"parity_ok": "true"}, "parity_ok"),
            "logits claim absent": ({"finite_logits": None}, "finite_logits"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                doc = ok_longctx(NEMO_VAR, NEMO_SHA)
                key = list(over)[0]
                if over[key] is None:
                    doc.pop(key)
                else:
                    doc.update(over)
                verdict, reason = Q.check_longctx(doc, NEMO_VAR, pins, None)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)


class TestM5Server(GateCase):
    def test_server_passes_with_all_acceptances_met(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        verdict, reason = Q.check_server(ok_server(NEMO_VAR, NEMO_SHA), NEMO_VAR, pins, None)
        self.assertEqual("PASS", verdict, reason)

    def test_server_refuses_every_unmet_acceptance(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        for key in Q.SERVER_BOOL_KEYS:
            for label, value in (("false", False), ("string", "true"), ("absent", None)):
                with self.subTest(acceptance=key, fault=label):
                    doc = ok_server(NEMO_VAR, NEMO_SHA)
                    if value is None:
                        doc.pop(key)
                    else:
                        doc[key] = value
                    verdict, reason = Q.check_server(doc, NEMO_VAR, pins, None)
                    self.assertEqual("FAIL", verdict)
                    self.assertIn(key, reason)

    def test_server_prefix_replay_only_when_measured_and_consistent(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        ok = ok_server(NEMO_VAR, NEMO_SHA, prefix_cache_ms=400.0, cold_prompt_ms=2000.0,
                       prefix_replay_speedup=5.0)
        self.assertEqual("PASS", Q.check_server(ok, NEMO_VAR, pins, None)[0])
        faults = {
            "prefix timing alone": ({"prefix_cache_ms": 400.0}, "must come together"),
            "cold timing alone": ({"cold_prompt_ms": 2000.0}, "must come together"),
            "prefix not faster": ({"prefix_cache_ms": 2000.0, "cold_prompt_ms": 2000.0},
                                  "not below cold_prompt_ms"),
            "contradictory speedup": ({"prefix_cache_ms": 400.0, "cold_prompt_ms": 2000.0,
                                       "prefix_replay_speedup": 9.0}, "contradictory prefix speedups"),
            "boolean timing": ({"prefix_cache_ms": True, "cold_prompt_ms": 2000.0}, "prefix_cache_ms"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                doc = ok_server(NEMO_VAR, NEMO_SHA)
                doc.update(over)
                verdict, reason = Q.check_server(doc, NEMO_VAR, pins, None)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)


class TestM6Sidecar(GateCase):
    def test_sidecar_passes_on_the_pinned_pair(self):
        ev = self.tree()
        verdict, reason = Q.check_sidecar(ok_sidecar(NEMO_VAR, NEMO_SHA, SC_SHA), NEMO_VAR,
                                          self.pins(ev), SC_VAR)
        self.assertEqual("PASS", verdict, reason)
        self.assertIn(SC_VAR, reason)

    def test_sidecar_refuses_mismatch_zero_rejections_or_corrupt_state(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA), SC_VAR: (SC_FILE, SC_BYTES, SC_SHA)}
        faults = {
            "one id unmatched": ({"greedy_ids_matched": 239}, "greedy_ids_matched 239 != greedy_ids_total 240"),
            "zero total": ({"greedy_ids_total": 0}, "greedy_ids_total"),
            "boolean ids": ({"greedy_ids_matched": True}, "greedy_ids_matched"),
            "no rejections exercised": ({"rejections_exercised": 0}, "at least 1"),
            "boolean rejections": ({"rejections_exercised": True}, "at least 1"),
            "corrupt state": ({"no_corrupt_state": False}, "no_corrupt_state"),
            "corrupt claim string": ({"no_corrupt_state": "none"}, "no_corrupt_state"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                verdict, reason = Q.check_sidecar(ok_sidecar(NEMO_VAR, NEMO_SHA, SC_SHA, **over),
                                                  NEMO_VAR, pins, SC_VAR)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)

    def test_sidecar_needs_a_pinned_sidecar_variant(self):
        pins = {NEMO_VAR: (NEMO_FILE, NEMO_BYTES, NEMO_SHA)}
        verdict, reason = Q.check_sidecar(ok_sidecar(NEMO_VAR, NEMO_SHA), NEMO_VAR, pins, None)
        self.assertEqual("BLOCKED", verdict)
        self.assertIn("--sidecar-variant", reason)

    def test_cascade3_sidecar_is_blocked_unless_requested(self):
        """Explicit --check sidecar on cascade3 BLOCKs as not applicable unless --sidecar-variant
        is given, at which point it grades exactly like any other sidecar."""
        ev = self.tree(family=CASCADE, variant=C3_VAR, vfile=C3_FILE, vbytes=C3_BYTES, vsha=C3_SHA)
        proc = ev.run(cwd=self.elsewhere(), check="sidecar")
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("BLOCKED sidecar: sidecar: not applicable to family cascade3", proc.stdout)
        path = ev.obs_file("sidecar-obs.json", ok_sidecar(C3_VAR, C3_SHA, SC_SHA))
        proc2 = ev.run(cwd=self.elsewhere(), check="sidecar", sidecar=True, sidecar_obs=path)
        self.assertEqual(0, proc2.returncode, proc2.stdout + proc2.stderr)
        self.assertIn("PASS sidecar", proc2.stdout)


class TestM7Aggregates(GateCase):
    def _full_args(self, ev):
        bind = SC_SHA if ev.with_sidecar else None
        return dict(check="all", manifest=ev.manifest,
                    kld_obs=ev.obs_file("kld.json", ok_kld(ev.variant, ev.vsha, bind)),
                    perf_obs=ev.obs_file("perf.json", ok_perf(ev.variant, ev.vsha, bind)),
                    longctx_obs=ev.obs_file("longctx.json", ok_longctx(ev.variant, ev.vsha, bind)),
                    server_obs=ev.obs_file("server.json", ok_server(ev.variant, ev.vsha, bind)))

    def test_check_all_passes_for_nemochonk_with_the_sidecar(self):
        ev = self.tree()
        args = self._full_args(ev)
        args.update(sidecar=True,
                    sidecar_obs=ev.obs_file("sidecar.json", ok_sidecar(ev.variant, ev.vsha, SC_SHA)))
        proc = ev.run(cwd=self.elsewhere(), **args)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        lines = self.verdicts(proc.stdout)
        self.assertEqual([], [l for l in lines if not l.startswith("PASS ")])
        for check in ("identity", "kld", "perf", "longctx", "server", "sidecar"):
            self.assertIn("PASS " + check, proc.stdout)

    def test_check_all_passes_for_cascade3_without_the_sidecar(self):
        ev = self.tree(family=CASCADE, variant=C3_VAR, vfile=C3_FILE, vbytes=C3_BYTES,
                       vsha=C3_SHA, with_sidecar=False)
        args = self._full_args(ev)
        proc = ev.run(cwd=self.elsewhere(), **args)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertNotIn("sidecar", proc.stdout)
        self.assertIn("PASS identity", proc.stdout)
        self.assertIn("PASS server", proc.stdout)

    def test_check_all_blocks_each_missing_evidence_file(self):
        ev = self.tree()
        full = self._full_args(ev)
        full.update(sidecar=True,
                    sidecar_obs=ev.obs_file("sidecar.json", ok_sidecar(ev.variant, ev.vsha, SC_SHA)))
        for missing in ("kld_obs", "perf_obs", "longctx_obs", "server_obs", "sidecar_obs"):
            with self.subTest(missing=missing):
                args = {k: v for k, v in full.items() if k != missing}
                proc = ev.run(cwd=self.elsewhere(), **args)
                self.assertEqual(1, proc.returncode)
                check = missing.replace("_obs", "")
                self.assertIn("BLOCKED " + check, proc.stdout)
                self.assertIn("--" + check + "-obs not given", proc.stdout)
                self.assertNotIn("PASS " + check, proc.stdout)

    def test_check_all_fails_each_defective_evidence_file(self):
        ev = self.tree()
        full = self._full_args(ev)
        full.update(sidecar=True,
                    sidecar_obs=ev.obs_file("sidecar.json", ok_sidecar(ev.variant, ev.vsha, SC_SHA)))
        for bad_key in ("kld_obs", "perf_obs", "longctx_obs", "server_obs", "sidecar_obs"):
            with self.subTest(defective=bad_key):
                args = dict(full)
                args[bad_key] = ev.obs_file(bad_key + "-bad.json", ["not an object"])
                proc = ev.run(cwd=self.elsewhere(), **args)
                self.assertEqual(1, proc.returncode)
                check = bad_key.replace("_obs", "")
                self.assertTrue(any(l.startswith("FAIL " + check) for l in self.verdicts(proc.stdout)),
                                proc.stdout)

    def test_check_all_fails_when_one_check_fails_and_earlier_passes_stay(self):
        ev = self.tree()
        args = self._full_args(ev)
        args.update(sidecar=True,
                    sidecar_obs=ev.obs_file("sidecar.json", ok_sidecar(ev.variant, ev.vsha, SC_SHA)))
        args["server_obs"] = ev.obs_file("server-bad.json",
                                         ok_server(ev.variant, ev.vsha, SC_SHA, stream_sse_ok=False))
        proc = ev.run(cwd=self.elsewhere(), **args)
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("FAIL server", proc.stdout)
        self.assertIn("PASS identity", proc.stdout)


class TestM8ScanPinInventory(GateCase):
    def _model_dir(self, files):
        d = os.path.join(self.base, "models dir")
        os.makedirs(d, exist_ok=True)
        for name, data in files.items():
            _write(os.path.join(d, name), data)
        return d

    def test_inventory_lists_gguf_files_with_bytes_and_sha(self):
        d = self._model_dir({"alpha.gguf": "AAA", "beta.gguf": "BBBB", "notes.txt": "skip me"})
        code, lines = Q.scan_pin_inventory(d, None)
        self.assertEqual(0, code)
        body = [l for l in lines if l.startswith(("alpha", "beta"))]
        self.assertEqual(2, len(body))
        alpha = [l for l in body if l.startswith("alpha")][0].split("\t")
        self.assertEqual("alpha.gguf", alpha[1])
        self.assertEqual("3", alpha[2])
        self.assertEqual(hashlib.sha256(b"AAA").hexdigest(), alpha[3])

    def test_verification_reports_OK_MISMATCH_MISSING_and_exits_nonzero(self):
        d = self._model_dir({"x.gguf": "data", "y.gguf": "other"})
        good = _tsv("v1", "x.gguf", 4, hashlib.sha256(b"data").hexdigest())
        wrong = _tsv("v2", "y.gguf", 5, hashlib.sha256(b"nope").hexdigest())
        absent = _tsv("v3", "z.gguf", 1, hashlib.sha256(b"z").hexdigest())
        pin = os.path.join(self.root, "scan-pin.tsv")
        _write(pin, good + wrong + absent)
        pins, errs = Q.pin_rows(pin)
        self.assertEqual([], errs)
        code, lines = Q.scan_pin_inventory(d, pins)
        self.assertEqual(1, code)
        self.assertTrue(any(l.startswith("OK v1") for l in lines), lines)
        self.assertTrue(any(l.startswith("MISMATCH v2") for l in lines), lines)
        self.assertTrue(any(l.startswith("MISSING v3") for l in lines), lines)

    def test_cli_inventory_and_verification_modes(self):
        d = self._model_dir({"s.gguf": "hello"})
        sha = hashlib.sha256(b"hello").hexdigest()
        ev = Evidence(os.path.join(self.base, "inv tree"), with_sidecar=False)

        good_pin = os.path.join(self.root, "scan-pin2.tsv")
        _write(good_pin, _tsv("s", "s.gguf", 5, sha))
        proc = ev.run(cwd=self.elsewhere(), scan=d, pin=good_pin)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("OK s\ts.gguf\t5\t" + sha, proc.stdout)

        bad_pin = os.path.join(self.root, "scan-pin3.tsv")
        _write(bad_pin, _tsv("s", "s.gguf", 5, hashlib.sha256(b"tampered").hexdigest()))
        proc2 = ev.run(cwd=self.elsewhere(), scan=d, pin=bad_pin)
        self.assertEqual(1, proc2.returncode, proc2.stdout + proc2.stderr)
        self.assertIn("MISMATCH s", proc2.stdout)

        proc3 = ev.run(cwd=self.elsewhere(), scan=d)
        self.assertEqual(0, proc3.returncode, proc3.stdout + proc3.stderr)
        self.assertIn("s.gguf\t5\t" + sha, proc3.stdout)

    def test_missing_directory_is_refused(self):
        code, lines = Q.scan_pin_inventory(os.path.join(self.base, "no such dir"), None)
        self.assertEqual(1, code)
        self.assertIn("directory missing", "; ".join(lines))


if __name__ == "__main__":
    unittest.main(verbosity=2)

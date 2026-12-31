"""GPU-free unit and CLI fixtures for the Ruby 2.2.4 planner."""

from http.client import HTTPMessage
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ruby
import ruby_models_api
import ruby_router
from ruby_kit import fit, library, plan224, planner, profiles
from ruby_kit.common import KitError

BASE = {
    "model": "fixture", "cards": [16], "weights_gib": 8, "ctx": 8192, "slots": 1, "mtp": 0,
    "model_facts": {"arch": "qwen35", "work_gib": 1, "kv_kib": 64, "host_base_gib": 0},
}


def gguf_file(path, metadata, tensors):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, val in metadata.items():
        header += string(key)
        header += struct.pack("<II", 4, val) if isinstance(val, int) else struct.pack("<I", 8) + string(val)
    data = b""
    for name, dims in tensors.items():
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", 0, len(data))
        size = 4
        for d in dims:
            size *= d
        data += bytes((size + 31) // 32 * 32)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def model_file(path, shards=1):
    dims = {"context_length": 262144, "embedding_length": 32, "block_count": 2, "feed_forward_length": 64,
            "attention.head_count": 4, "attention.head_count_kv": 2, "attention.key_length": 256,
            "ssm.conv_kernel": 4, "ssm.inner_size": 32, "ssm.state_size": 16, "ssm.time_step_rank": 4,
            "ssm.group_count": 2, "full_attention_interval": 1}
    meta = {"general.architecture": "qwen35", **{"qwen35." + key: val for key, val in dims.items()}}
    if shards > 1:
        meta.update({"split.count": shards, "split.no": 0})
    tensors = {"token_embd.weight": (32, 32)}
    for layer in (0, 1):
        tensors.update({"blk.%d.%s.weight" % (layer, name): (32, 32) for name in
                        ("attn_q", "attn_k", "attn_output", "ffn_up", "ffn_down")})
    gguf_file(path, meta, tensors)


class PurePlan(unittest.TestCase):
    def test_a_split_model_gets_one_split_setting(self):
        import ruby
        for env, want in (({}, "1,0"), ({"G9_TSPLIT": "0"}, "1,0"), ({"G9_SPLIT": "0,1"}, "0,1"), ({"G9_TSPLIT": "0,1"}, None), ({"G9_RSPLIT": "0,1"}, None)):
            entry = {"file": "x.gguf", "split": True, "ctx": 4096, "env": env}
            self.assertEqual(ruby.server_args(entry, "/models")[1].get("G9_SPLIT"), want, env)

    def test_card_capacity_boundary(self):
        trial = plan224.plan(BASE)
        edge = trial["cards"][0]["used_gib"] + plan224.RESERVE
        for delta, passed in [(-0.000001, False), (0, True), (0.000001, True)]:
            with self.subTest(delta=delta):
                result = plan224.plan(dict(BASE, cards=[edge + delta]))
                self.assertIs(result["fits"], passed)
                card = result["cards"][0]
                self.assertAlmostEqual(card["capacity_gib"], card["budget_gib"] + card["reserved_gib"])
                self.assertAlmostEqual(card["used_gib"], card["weights_gib"] + card["kv_gib"] + card["work_gib"])
                self.assertEqual(result["limiting_card"], 0)

    def test_pair_uneven_and_unused_card(self):
        result = plan224.plan(dict(BASE, cards=[16, 32], weights_gib=34))
        self.assertTrue(result["fits"])
        self.assertEqual(result["settings"]["layout"], "layer")
        self.assertGreater(result["cards"][1]["weights_gib"], result["cards"][0]["weights_gib"])
        result = plan224.plan(dict(BASE, cards=[16, 32]))
        self.assertEqual(result["active_cards"], [1])
        self.assertEqual(result["cards"][0]["used_gib"], 0)

    def test_presets_and_explicit_overrides(self):
        for preset, (ctx, slots, _) in plan224.PRESETS.items():
            payload = {**BASE, "preset": preset}
            payload.pop("ctx")
            payload.pop("slots")
            chosen = plan224.plan(payload)["settings"]
            self.assertEqual((chosen["ctx"], chosen["slots"]), (ctx, slots))
        result = plan224.plan(dict(BASE, preset="agents", slots=1, mtp=False, kv="tq4"))
        self.assertEqual(result["settings"]["mtp"], 0)
        self.assertEqual(result["settings"]["slots"], 1)
        self.assertLess(result["cards"][0]["kv_gib"], plan224.plan(BASE)["cards"][0]["kv_gib"])

    def test_unsupported_and_unknown(self):
        with patch("builtins.open", side_effect=AssertionError("plan must not open files")):
            self.assertIsNone(plan224.plan(dict(BASE, model_facts={}))["fits"])
            self.assertFalse(plan224.plan(dict(BASE, layout="row", cards=[16, 16]))["fits"])
            self.assertIsNone(plan224.plan(dict(BASE, layout="tensor", cards=[16, 16]))["fits"])
            self.assertFalse(plan224.plan(dict(BASE, model="../private"))["fits"])
            self.assertFalse(plan224.plan(dict(BASE, slots=True))["fits"])
        for cards in ([float("nan")], [float("inf")], [10**300], [], [True]):
            self.assertFalse(plan224.plan(dict(BASE, cards=cards))["fits"])
        self.assertIsNone(plan224.plan(dict(BASE, model_facts=dict(BASE["model_facts"], arch="qwen4exp"),
                                           kv_host=True))["fits"])

    def test_qwen4_quantized_cache_keeps_indexer_and_shared_bytes(self):
        # Values from the existing Qwen4 GGUF fixture, MTP off. F16 stores
        # 20,480 KV bytes and 3,264 indexer bytes per slot-token plus 64 shared.
        facts = {"arch": "qwen4exp", "work_gib": 1, "host_base_gib": 0,
                 "kv_kib": 23744 / 1024, "kv_indexer_kib": 3264 / 1024, "kv_shared_kib": 64 / 1024}
        for kv, weights, old_gib, expected_gib in (
            ("q8_0", 8, 6.149, 6.9140625), ("tq4", 11, 3.074, 4.2578125)
        ):
            with self.subTest(kv=kv):
                uniform = (facts["kv_kib"] * 4 + facts["kv_shared_kib"]) * (0.53 if kv == "q8_0" else 0.265) / 8
                self.assertAlmostEqual(uniform, old_gib, places=3)
                payload = dict(BASE, model="qwen4", ctx=131072, slots=4, weights_gib=weights, kv=kv, model_facts={})
                self.assertLess(weights + facts["work_gib"] + plan224.STARTUP + uniform, 16 - plan224.RESERVE)
                incomplete = {k: v for k, v in facts.items() if k != "kv_indexer_kib"}
                without_breakdown = plan224.plan(dict(payload, model_facts=incomplete))
                self.assertIsNone(plan224.plan(payload)["fits"])
                self.assertIsNone(without_breakdown["fits"])
                self.assertIsNone(without_breakdown["cards"][0]["kv_gib"])
                result = plan224.plan(dict(payload, model_facts=facts))
                self.assertEqual(result["cards"][0]["kv_gib"], expected_gib)
                self.assertIs(result["fits"], False)
                result = plan224.plan(dict(payload, cards=[32], model_facts=facts))
                self.assertIs(result["fits"], True)
                split = plan224.plan(dict(payload, cards=[16, 16], layout="layer", model_facts=facts))
                shared_gib = facts["kv_shared_kib"] * payload["ctx"] / (1 << 20)
                self.assertAlmostEqual(sum(row["kv_gib"] for row in split["cards"]), expected_gib + shared_gib)

    def test_qwen4_rejects_inconsistent_indexer_facts(self):
        payload = dict(BASE, model="qwen4", kv="q8_0")
        self.assertIsNone(plan224.plan(dict(payload, model_facts={"kv_kib": 26, "kv_indexer_kib": 3}))["fits"])
        impossible = dict(payload, model_facts={"kv_kib": 26, "kv_indexer_kib": 27, "kv_shared_kib": 0})
        self.assertFalse(plan224.plan(impossible)["fits"])
        self.assertTrue(plan224.plan(dict(payload, kv="f16"))["fits"])

    def test_host_kv_uses_remaining_device_rows_at_selected_format(self):
        payload = dict(BASE, model="qwen4", ctx=65536, slots=2, kv="tq4", kv_host=True)
        facts = {"host_base_gib": 4, "host_kv_kib": 16, "host_kv_work_gib": 2, "kv_shared_kib": 0.125}
        self.assertIsNone(plan224.plan(dict(payload, model_facts=facts))["fits"])
        result = plan224.plan(dict(payload, model_facts=dict(facts, host_kv_device_kib=2)))
        self.assertAlmostEqual(result["cards"][0]["kv_gib"], (2 * 2 + 0.125) / 16)
        self.assertAlmostEqual(result["host_gib"], 6)

    def test_legacy_zero_free_card(self):
        card = {"vram": 16 * plan224.GIB, "free": 0, "index": 0}
        self.assertEqual(planner.free(card), 0)

    def test_source_comparison_and_secret_removal(self):
        secret = "secret-value-12345678"
        actual = profiles.snapshot({"ctx": 8192, "slots": 2, "split": True,
                                    "args": ["--ctx", "16384", "--api-key", secret, "--parallel", "3"],
                                    "env": {"API_KEY": secret}}, {"G9_KV": "tq4", "API_KEY": secret}, 32768)
        diff = profiles.compare(profiles.snapshot(), actual)
        text = json.dumps(diff)
        self.assertIn("Rename --parallel", text)
        self.assertIn("process environment", text)
        self.assertIn("launch arguments", text)
        self.assertIn("client window exceeds", text)
        self.assertNotIn(secret, text)


class LaunchCompatibility(unittest.TestCase):
    def test_preserve_relative_lookup_and_single_existing_head_argument(self):
        entry = {"file": "model.gguf", "mtp_file": "new-head.gguf",
                 "args": ["--mtp-file", "legacy-head.gguf", "--adapter", "private/ad.gguf"],
                 "env": {"G9_PLE": "./relative/lookup.gguf", "G9_SPLIT": "0,1"}, "split": True}
        argv, env = ruby.server_args(entry, "models")
        self.assertEqual(env["G9_PLE"], "./relative/lookup.gguf")
        self.assertEqual(env["G9_SPLIT"], "0,1")
        self.assertEqual(argv.count("--mtp-file"), 1)
        self.assertIn("legacy-head.gguf", argv)
        self.assertEqual(argv.count("--adapter"), 1)
        self.assertNotIn("--split", argv)
        self.assertNotIn("G9_ADAPTER", env)
        managed, _ = ruby.server_args(dict(entry, args=[]), "models")
        self.assertEqual(managed.count("--mtp-file"), 1)
        self.assertEqual(managed[-1], os.path.join("models", "new-head.gguf"))


class Fixtures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.model = self.dir / "fixture.gguf"
        self.registry = self.dir / "ruby-models.json"
        model_file(self.model)
        keep = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
        self.env = {k: os.environ[k] for k in keep if k in os.environ}
        self.env["PYTHONUTF8"] = "1"

    def cli(self, *args, payload=None, code=0):
        command = [sys.executable, "-B", str(ROOT / "scripts" / "ruby.py"), *map(str, args)]
        if args[0] != "plan":
            command += ["--models-dir", str(self.dir), "--registry", str(self.registry), "--vram", "16,16"]
        result = subprocess.run(command, input=payload, cwd=self.dir, env=self.env,
                                capture_output=True, text=True, timeout=10, encoding="utf-8")
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout

    def test_plan_cli_matches_pure(self):
        actual = self.cli("plan", payload=json.dumps(BASE))
        self.assertEqual(json.loads(actual), plan224.plan(BASE))

    def test_configure_uses_per_slot_kv_and_serializes(self):
        one = json.loads(self.cli("configure", self.model, "--json", "--preset", "chat", "--layout", "single"))
        two = json.loads(self.cli("configure", self.model, "--json", "--preset", "chat", "--slots", 2, "--layout", "single"))
        self.assertTrue(one["fits"])
        self.assertGreater(two["cards"][0]["kv_gib"], one["cards"][0]["kv_gib"])
        self.assertEqual(two["settings"]["slots"], 2)
        split = json.loads(self.cli("configure", self.model, "--json", "--layout", "layer", "--kv", "tq4"))
        self.assertTrue(split["fits"])
        self.assertEqual(split["settings"]["first_home_layer"], 1)
        self.assertEqual(split["active_cards"], [0, 1])
        command = self.cli("configure", self.model, "--kv", "tq4", "--save", "fixture")
        self.assertIn("KV=tq4", command)
        self.assertEqual(json.loads(self.registry.read_text())["models"]["fixture"]["kv"], "tq4")

    def protected_load(self, name, status, *, api_key="fixture-client", admin_key="fixture-admin"):
        registry = json.loads(self.registry.read_text())
        with patch.object(ruby_router.Router, "_free_port", return_value=1):
            router = ruby_router.Router(registry, str(self.dir), ruby.detect_cards("16,16"),
                                        "unused-test-backend", str(self.dir))
        handler = ruby_router.Handler.__new__(ruby_router.Handler)
        handler.router, handler.command = router, "POST"
        handler.path = "/ruby/v1/models/" + name + "/load"
        handler.headers = HTTPMessage()
        handler.api_key, handler.models_admin_key = "fixture-client", "fixture-admin"
        handler.models_admin_enabled = ruby_models_api.admin_enabled(handler.api_key, handler.models_admin_key, True)
        if api_key:
            handler.headers["Authorization"] = "Bearer " + api_key
        if admin_key:
            handler.headers["X-Ruby-Model-Admin-Key"] = admin_key

        def fake_ready(backend):
            backend.state = "ready"

        with patch.object(handler, "send_json", side_effect=lambda code, data, **kwargs: code), patch.object(
            router, "_start", side_effect=fake_ready
        ) as start:
            self.assertEqual(ruby_models_api.serve(handler, urlsplit(handler.path)), status)
            self.assertEqual(start.call_count, int(status == 200))

    def test_plain_planner_saves_allow_authenticated_protected_cold_load(self):
        projector = self.dir / "vision.gguf"
        gguf_file(projector, {"general.architecture": "clip", "clip.vision.projector_type": "qwen2vl"},
                  {"mm.2.weight": (32, 32)})
        for kv in ("f16", "q8_0", "tq4"):
            with self.subTest(kv=kv):
                self.cli("configure", self.model, "--preset", "chat", "--kv", kv, "--mmproj", projector, "--save", kv)
                self.protected_load(kv, 401, api_key=None)
                self.protected_load(kv, 403, admin_key=None)
                self.protected_load(kv, 200)
                entry = json.loads(self.registry.read_text())["models"][kv]
                self.assertNotIn("env", entry)
                self.assertNotIn("args", entry)
                self.assertEqual(entry["kv"], kv)

    def test_save_keeps_required_env_and_explains_protected_load_limit(self):
        self.env["G9_KV"] = "q8_0"
        output = self.cli("configure", self.model, "--preset", "chat", "--kv", "f16", "--save", "forced-f16")
        entry = json.loads(self.registry.read_text())["models"]["forced-f16"]
        self.assertEqual(entry["env"], {"G9_KV": "f16"})
        self.assertIn("Protected cold load is unavailable", output)
        self.assertIn("G9_KV", output)
        self.protected_load("forced-f16", 501)

    def test_save_distinguishes_discovered_and_explicit_heads(self):
        head = self.dir / "custom-head.gguf"
        gguf_file(head, {"general.architecture": "qwen35", "qwen35.embedding_length": 32},
                  {"blk.2.nextn.eh_proj.weight": (32, 32)})
        self.cli("library", "register", self.model, "--name", "source", "--mtp-head", head)
        out = self.cli("configure", "source", "--preset", "chat", "--save", "manual-head")
        self.assertIn("custom launch arguments", out)
        entries = json.loads(self.registry.read_text())["models"]
        self.assertEqual(entries["manual-head"]["args"], ["--mtp-file", str(head)])
        self.assertNotIn("mtp_file", entries["manual-head"])
        self.protected_load("manual-head", 501)

        (self.dir / "mtp-fixture.gguf").write_bytes(head.read_bytes())
        self.cli("configure", self.model, "--preset", "chat", "--layout", "layer", "--save", "layer-head")
        saved = json.loads(self.registry.read_text())["models"]["layer-head"]
        self.assertNotIn("args", saved)
        self.assertNotIn("env", saved)
        self.assertEqual(saved["mtp"], "auto")
        self.assertTrue(saved["split"])
        self.protected_load("layer-head", 200)

    def test_qwen_part_legacy_kv_flag_matches_explicit_format(self):
        loaded = planner.Loaded(str(self.model)).need_chat()
        model, config = loaded.m, loaded.c
        for old, new in ((False, "f16"), (True, "q8_0")):
            legacy = fit.qwen_part(model, config, q8=old, ckpt=0, mtp=False, head=None,
                                   lo=0, hi=config.n_layer, home=True)
            specific = fit.qwen_part(model, config, new, 0, False, None, 0, config.n_layer, True)
            self.assertEqual(legacy.need(8192), specific.need(8192))

    def test_configure_metadata_boundaries(self):
        loaded = planner.Loaded(str(self.model)).need_chat()
        cards = [{"index": 0, "vram": 16 * plan224.GIB, "free": 16 * plan224.GIB}]
        p = fit.plan(loaded.m, loaded.c, "tq4")
        boundary = p.need(8192)
        for delta, fits in ((-1, False), (0, True), (1, True)):
            cards[0]["free"] = boundary + delta
            result = planner.one_card(loaded, cards[0], "tq4", False)
            self.assertEqual(result.max_ctx >= 8192, fits)

    def test_library_shards_projector_registration_and_install_preview(self):
        shard = self.dir / "shards-00001-of-00002.gguf"
        model_file(shard, shards=2)
        _, info = library.audit(str(shard), {})
        self.assertEqual(info["files"][1]["status"], "missing")
        wrong = self.dir / "wrong.gguf"
        gguf_file(wrong, {"general.architecture": "clip", "clip.vision.projector_type": "qwen2vl"}, {"mm.2.weight": (32, 64)})
        self.cli("library", "register", self.model, "--name", "fixture", "--mmproj", wrong, code=1)
        self.assertFalse(self.registry.exists())
        good = self.dir / "good.gguf"
        gguf_file(good, {"general.architecture": "clip", "clip.vision.projector_type": "qwen2vl"}, {"mm.2.weight": (32, 32)})
        data = json.loads(self.cli("library", "register", self.model, "--name", "fixture", "--mmproj", good))
        self.assertTrue(data["registered"])
        self.assertEqual(data["storage_bytes"], self.model.stat().st_size + good.stat().st_size)
        listing = json.loads(self.cli("library", "list", "fixture"))
        self.assertEqual(listing["models"][0]["files"][-1]["status"], "present")
        preview = json.loads(self.cli("library", "install-preview", "qwen4", "--no-vision"))
        self.assertGreater(preview["download_bytes"], 0)
        self.assertIn("--no-vision", preview["install_argv"])
        self.assertNotIn(str(self.dir), json.dumps(preview))
        self.assertNotIn(str(self.dir), json.dumps(listing))

    def test_structured_output_hides_secrets_and_paths(self):
        self.cli("library", "register", self.model, "--name", "fixture")
        registry = json.loads(self.registry.read_text())
        value = "sk-fixture-secret-1234"
        registry["models"]["fixture"]["args"] = ["--api-key", value, "--api-key-file", str(self.dir / "credentials")]
        self.registry.write_text(json.dumps(registry), encoding="utf-8")
        for actual in (self.cli("compare", "defaults", "fixture", "--json"),
                       self.cli("configure", "fixture", "--json"), self.cli("library", "list")):
            self.assertNotIn(value, actual)
            self.assertNotIn(str(self.dir), actual)
        self.registry.write_text(json.dumps({"models": {"missing": {"file": str(self.dir / "private.gguf")}}}),
                                 encoding="utf-8")
        actual = self.cli("library", "list", "missing")
        self.assertNotIn(str(self.dir), actual)
        self.assertNotIn("private.gguf", actual)

    def test_standalone_adapter_and_layer_use_one_selector_each(self):
        adapter = self.dir / "adapter.gguf"
        target = "blk.0.attn_q.weight"
        gguf_file(adapter, {"general.architecture": "qwen35", "general.type": "adapter", "adapter.type": "lora"},
                  {target + ".lora_a": (32, 2), target + ".lora_b": (2, 32)})
        output = self.cli("configure", self.model, "--layout", "layer", "--adapter", adapter)
        native = output.split("Native launch preview", 1)[1].split("Docker launch preview", 1)[0]
        self.assertEqual(native.count("G9_ADAPTER="), 1)
        self.assertEqual(native.count("G9_SPLIT="), 1)
        self.assertNotIn(" --adapter ", native)
        self.assertNotIn(" --split ", native)
        self.assertNotIn("G9_TSPLIT=", native)
        self.assertNotIn("G9_RSPLIT=", native)

    def test_profile_round_trip_and_backup(self):
        self.cli("configure", self.model, "--preset", "chat", "--save", "fixture")
        data = json.loads(self.cli("profile", "export", "fixture"))
        data["settings"]["ctx"] = 16384
        file = self.dir / "desired.json"
        file.write_text(json.dumps(data), encoding="utf-8")
        comparison = json.loads(self.cli("compare", "fixture", "--profile", file, "--json"))
        changes = {change["key"]: change for change in comparison["changes"]}
        self.assertEqual(changes["ctx"]["after"]["value"], 16384)
        self.cli("compare", "fixture", "--profile", file, "--apply", "--yes")
        entry = json.loads(self.registry.read_text())["models"]["fixture"]
        self.assertEqual(entry["ctx"], 16384)
        self.assertNotIn("env", entry)
        self.protected_load("fixture", 200)
        self.assertTrue(any(self.dir.glob("ruby-models.json.ruby-backup-*")))

        data["env"]["G9_SPEC_ADAPT"] = "1"
        file.write_text(json.dumps(data), encoding="utf-8")
        output = self.cli("compare", "fixture", "--profile", file, "--apply", "--yes")
        entry = json.loads(self.registry.read_text())["models"]["fixture"]
        self.assertEqual(entry["env"], {"G9_SPEC_ADAPT": "1"})
        self.assertIn("Protected cold load is unavailable", output)
        self.protected_load("fixture", 501)

    def test_missing_companion_roles(self):
        loaded = planner.Loaded(str(self.model)).need_chat()
        fake = self.dir / "head.gguf"
        gguf_file(fake, {"general.architecture": "qwen35"}, {"bad.weight": (32, 32)})
        with self.assertRaisesRegex(KitError, "MTP head is incompatible"):
            library.companion(str(fake), "MTP head", loaded)
        with self.assertRaisesRegex(KitError, "compatible per-layer embedding"):
            library.companion(str(fake), "lookup table", loaded)
        _, info = library.audit(str(self.model), {"MTP head": str(fake), "projector": str(self.dir / "missing.gguf")})
        self.assertEqual([row["status"] for row in info["files"]], ["present", "incompatible", "missing"])


if __name__ == "__main__":
    unittest.main()

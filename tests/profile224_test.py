"""CPU-only compatibility checks with synthetic GGUFs and rendered commands."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ruby
from ruby_kit import planner, tuning
from ruby_kit.common import KitError


def gguf(path, metadata, tensor_names):
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_names), len(metadata))
    for key, value in metadata.items():
        header += string(key)
        header += struct.pack("<II", 4, value) if isinstance(value, int) else struct.pack("<I", 8) + string(value)
    for i, name in enumerate(tensor_names):
        header += string(name) + struct.pack("<IQQIQ", 2, 32, 32, 0, i * 4096)
    path.write_bytes(header + bytes(-len(header) % 32) + bytes(len(tensor_names) * 4096))


def model_file(path, width=256):
    dims = {"context_length": 262144, "embedding_length": 32, "block_count": 2, "feed_forward_length": 64,
            "attention.head_count": 4, "attention.head_count_kv": 2, "attention.key_length": width,
            "ssm.conv_kernel": 4, "ssm.inner_size": 32, "ssm.state_size": 16, "ssm.time_step_rank": 4,
            "ssm.group_count": 2, "full_attention_interval": 1}
    metadata = {"general.architecture": "qwen35", **{"qwen35." + key: value for key, value in dims.items()}}
    tensors = ["token_embd.weight", *(f"blk.{i}.{k}.weight" for i in (0, 1) for k in
                                     ("attn_q", "attn_k", "attn_output", "ffn_up", "ffn_down"))]
    gguf(path, metadata, tensors)


class ProfileCompatibility(unittest.TestCase):
    def setUp(self):
        fixture_root = os.environ.get("RUBY_PROFILE_TEST_ROOT")
        self.directory = Path(tempfile.mkdtemp(dir=fixture_root) if fixture_root else
                              self.enterContext(tempfile.TemporaryDirectory()))
        self.models = self.directory / "models"
        self.models.mkdir()
        self.model = self.models / "fixture.gguf"
        self.registry = self.directory / "registry.json"
        model_file(self.model)
        self.env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR") if key in os.environ}

    def cli(self, *args, vram="16,16", status=0):
        command = [sys.executable, "-B", str(ROOT / "scripts" / "ruby.py"), *map(str, args),
                   "--models-dir", str(self.models), "--registry", str(self.registry), "--vram", vram]
        result = subprocess.run(command, cwd=self.directory, env=self.env, capture_output=True,
                                text=True, encoding="utf-8", timeout=10)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result

    def entry(self, name):
        return json.loads(self.registry.read_text())["models"][name]

    def test_configured_tq4_round_trips_single_and_layer_with_exact_fit(self):
        for layout in ("single", "layer"):
            with self.subTest(layout=layout):
                self.cli("configure", self.model, "--ctx", 8192, "--slots", 2, "--kv", "tq4",
                         "--no-mtp", "--layout", layout, "--save", layout)
                settings_path = self.directory / (layout + ".json")
                exported = json.loads(self.cli("profile", "export", layout).stdout)
                settings_path.write_text(json.dumps(exported))
                expected = {"ctx": 8192, "kv": "tq4", "slots": 2, "mtp": 0, "split": layout == "layer"}
                self.assertEqual(exported["settings"], expected)
                self.cli("profile", "check", settings_path)
                self.cli("profile", "import", settings_path, "--name", layout + "-copy", "--yes")
                record = self.entry(layout + "-copy")
                self.assertEqual(record["kv"], "tq4")
                self.assertEqual(record["split"], expected["split"])
                self.assertEqual(json.loads(self.cli("profile", "export", layout + "-copy").stdout)["settings"], expected)
                cards = ruby.detect_cards("16,16")
                fit, _ = planner.pick(planner.Loaded(str(self.model)), cards, 8192,
                                      kv="tq4", slots=2, split=expected["split"], mtp=False)
                fitted_gb = max(p.need(8192, 2) for p in fit.plans.values()) / ruby.GB
                self.assertAlmostEqual(ruby.need_gb(record["vram"], 8192, "tq4", expected["split"], 2),
                                       fitted_gb, delta=0.001)
                argv, _ = ruby.server_args(record, str(self.models))
                self.assertEqual(argv[argv.index("--kv") + 1], "tq4")
                if expected["split"]:
                    fail = self.cli("profile", "check", settings_path, vram="16", status=1)
                    self.assertIn("split needs two cards", fail.stderr)

    def test_tq4_preserves_explicit_mtp_depth_and_refuses_missing_head(self):
        head = self.models / "mtp-fixture.gguf"
        gguf(head, {"general.architecture": "qwen35", "qwen35.embedding_length": 32},
             ["blk.2.nextn.eh_proj.weight"])
        self.cli("configure", self.model, "--ctx", 8192, "--kv", "tq4", "--mtp", 1, "--save", "saved")
        path = self.directory / "profile.json"
        self.cli("profile", "export", "saved", "--out", path)
        self.assertEqual(json.loads(path.read_text())["settings"]["mtp"], 1)
        self.cli("profile", "import", path, "--name", "imported", "--yes")
        argv, _ = ruby.server_args(self.entry("imported"), str(self.models))
        self.assertEqual(argv[argv.index("--mtp") + 1], "1")
        missing_dir = self.directory / "without-head"
        missing_dir.mkdir()
        (missing_dir / self.model.name).write_bytes(self.model.read_bytes())
        self.models = missing_dir
        self.assertIn("requires an MTP head", self.cli("profile", "check", path, status=1).stderr)

    def test_tq4_profile_refuses_unrepresented_layout_overrides(self):
        self.cli("configure", self.model, "--ctx", 8192, "--kv", "tq4", "--save", "saved")
        path = self.directory / "profile.json"
        self.cli("profile", "export", "saved", "--out", path)
        self.env["G9_TSPLIT"] = "0,1"
        self.assertIn("Clear inherited G9_TSPLIT", self.cli("profile", "check", path, status=1).stderr)
        reg = json.loads(self.registry.read_text())
        reg["models"]["saved"]["env"] = {"G9_KV_HOST": "1"}
        self.registry.write_text(json.dumps(reg))
        self.assertIn("without host KV", self.cli("profile", "export", "saved", status=1).stderr)

    def test_tq4_profile_refuses_unsupported_head_geometry(self):
        model_file(self.model, width=128)
        profile = {"ruby_profile": 1, "model": {"file": self.model.name, "arch": "qwen35",
                                               "size_bytes": self.model.stat().st_size},
                   "settings": {"ctx": 8192, "kv": "tq4", "slots": 1, "mtp": 0, "split": False}}
        path = self.directory / "unsupported.json"
        path.write_text(json.dumps(profile))
        failure = self.cli("profile", "import", path, "--name", "bad", "--yes", status=1)
        self.assertIn("256-wide", failure.stderr)
        self.assertFalse(self.registry.exists())
        profile["model"]["arch"] = "inkling2"
        with self.assertRaisesRegex(KitError, "requires Qwen"):
            tuning.check(profile)

    def test_no_tq4_discount_without_gguf_fit_data(self):
        vram = {"weights_gb": 10, "buffers_gb": 2, "kv_kib": 64}
        self.assertEqual(ruby.need_gb(vram, 32768, "tq4", slots=2),
                         ruby.need_gb(vram, 32768, "f16", slots=2))

    def register_with_head(self, head):
        gguf(head, {"general.architecture": "qwen35", "qwen35.embedding_length": 32},
             ["blk.2.nextn.eh_proj.weight"])
        self.cli("library", "register", self.model, "--name", "custom", "--mtp-head", head)
        return self.entry("custom")

    def docker_argv(self, entry):
        with patch.dict(os.environ, {"RUBY_DOCKER_CMD": "1"}):
            command = ruby.docker_command(entry, "custom", str(self.models))
        return shlex.split(command.replace("\\\n", ""))

    def test_registered_head_rendered_in_docker_and_native(self):
        heads = self.models / "draft"
        heads.mkdir()
        head = heads / "chosen.gguf"
        entry = self.register_with_head(head)
        self.assertEqual(entry["mtp_file"], "draft/chosen.gguf")
        argv, _ = ruby.server_args(entry, str(self.models))
        self.assertEqual(argv[argv.index("--mtp-file") + 1], str(head))
        self.assertIn("ARGS=--mtp-file /models/draft/chosen.gguf", self.docker_argv(entry))
        self.assertIn("ARGS=--mtp-file none", self.docker_argv(dict(entry, args=["--mtp-file", "none"])))

    def test_registered_head_with_spaces_uses_a_single_read_only_bind(self):
        head = self.models / "chosen head.gguf"
        argv = self.docker_argv(self.register_with_head(head))
        mtp_arg = next(arg for arg in argv if arg.startswith("ARGS=--mtp-file "))
        container_path = mtp_arg.split()[-1]
        binds = [argv[i + 1] for i, token in enumerate(argv) if token == "-v"]
        self.assertIn(f"{head}:{container_path}:ro", binds)
        self.assertEqual(len(mtp_arg.split()), 2)

    def test_unmounted_head_refuses_docker_and_still_prints_native(self):
        head = self.directory / "outside.gguf"
        entry = self.register_with_head(head)
        with self.assertRaisesRegex(ValueError, "inside the mounted models directory"):
            self.docker_argv(entry)
        with patch.dict(os.environ, {"RUBY_DOCKER_CMD": "1"}), redirect_stdout(io.StringIO()) as out:
            ruby.print_command(entry, "custom", str(self.models))
        self.assertIn("inside the mounted models directory", out.getvalue())
        self.assertIn("--mtp-file " + str(head), out.getvalue())


if __name__ == "__main__":
    unittest.main()

"""Bitwise validation for native Z initial noise against the pinned CPU capture."""
import argparse
import json
from pathlib import Path
import subprocess
import unittest

from safetensors.torch import load_file
import torch


class NoiseTests(unittest.TestCase):
    def generate(self, seed):
        blob = subprocess.check_output([self.binary, str(seed)], timeout=10)
        self.assertEqual(len(blob), 16 * 64 * 64 * 4)
        return torch.frombuffer(bytearray(blob), dtype=torch.float32).view(16, 1, 64, 64)

    def compare(self, actual, expected, label):
        self.assertEqual(expected.dtype, torch.float32)
        self.assertEqual(expected.shape, actual.shape)
        self.assertTrue(torch.isfinite(actual).all())
        delta = (actual - expected).abs().max().item()
        mismatches = (actual.view(torch.int32) != expected.view(torch.int32)).sum().item()
        print(f"{label} max_abs={delta} mismatched_fp32_words={mismatches}")
        self.assertEqual(mismatches, 0)

    def test_saved_initial_tensors(self):
        for case in range(6):
            with self.subTest(case=case):
                directory = self.references / f"z-case-{case}"
                meta = json.loads((directory / "complete.json").read_text())
                seed = (17, 42)[case % 2]
                self.assertEqual((meta["case"], meta["family"], meta["seed"]), (case, "z", seed))
                self.assertEqual(meta["torch"], "2.8.0+cpu")
                expected = load_file(directory / "initial.safetensors")["value"]
                self.compare(self.generate(seed), expected, f"case={case} seed={seed}")

    def test_seeds(self):
        self.assertEqual(torch.__version__, "2.8.0+cpu")
        self.assertEqual(torch.version.git_version, "a1cb3cc05d46d198467bebbb6e8fba50a325d4e7")
        for seed in (0, 1, 17, 42, 123456789, 2**31, 2**32 - 1):
            with self.subTest(seed=seed):
                gen = torch.Generator(device="cpu").manual_seed(seed)
                data = torch.randn((1, 16, 64, 64), dtype=torch.float32, generator=gen)
                self.compare(self.generate(seed), data[0].unsqueeze(1), f"torch seed={seed}")

    def test_invalid_seed(self):
        for seed in ("", "-1", "+2", "1.5", "0x11", "17x", "4294967296"):
            with self.subTest(seed=seed):
                result = subprocess.run([self.binary, seed], capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    NoiseTests.binary = args.binary.resolve(strict=True)
    NoiseTests.references = args.references.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)

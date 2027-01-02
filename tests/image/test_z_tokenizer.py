"""Offline integration checks against the verified Z tokenizer and six saved CPU traces."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from capture import CASES


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import Qwen2Tokenizer

        cls.oracle = Qwen2Tokenizer.from_pretrained(str(cls.directory), local_files_only=True)

    def native(self, prompt, rejected=False, directory=None):
        raw = prompt.encode() if isinstance(prompt, str) else prompt
        result = subprocess.run([self.binary, directory or self.directory], input=raw,
                                capture_output=True, timeout=30)
        if rejected:
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, b"")
            self.assertNotIn(b"synthetic-marker", result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(set(output), {"attention_mask", "input_ids"})
        for values in output.values():
            self.assertEqual(len(values), 512)
            self.assertTrue(all(type(x) is int for x in values))
        return output

    def expected(self, prompt):
        text = self.oracle.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        return dict(self.oracle(text, padding="max_length", max_length=512,
                                truncation=False, return_token_type_ids=False))

    def test_saved_ids_and_masks(self):
        for case, (_, prompt, seed) in enumerate(CASES):
            with self.subTest(case=case):
                directory = self.references / f"z-case-{case}"
                meta = json.loads((directory / "complete.json").read_text())
                self.assertEqual((meta["family"], meta["case"], meta["prompt"], meta["seed"]),
                                 ("z", case, prompt, seed))
                saved = json.loads((directory / "tokens.json").read_text())
                self.assertEqual(self.native(prompt), saved)

    def test_text_and_framing(self):
        for prompt in (
            "  leading  and trailing  ", "\n\nA\tblue shelf\r\n", "We're I'D 0123456789...",
            "café and cafe\u0301", "雪の下の猫 🐾", "한글 \u1112\u1161\u11ab", "वर्ण १२",
            "x<|endoftext|>y", "<think>red</think>", "0" * 12, "a" * 1024,
        ):
            with self.subTest(prompt=prompt[:10]):
                self.assertEqual(self.native(prompt), self.expected(prompt))

    def test_context_boundary(self):
        # Qwen2 pre-tokenizes each digit separately, including repeated digits.
        overhead = sum(self.expected("1")["attention_mask"]) - 1
        exact = "1" * (512 - overhead)
        for prompt in (exact[:-1], exact):
            self.assertEqual(self.native(prompt), self.expected(prompt))
        self.assertEqual(sum(self.native(exact)["attention_mask"]), 512)
        self.native(exact + "1", rejected=True)

    def test_invalid_input(self):
        for prompt in (b"", b" \t\r\n", b"synthetic-marker\0x", b"\xc0\xa0", b"\xed\xa0\x80",
                       b"\xf0\x9f", b"\xf4\x90\x80\x80", "a" * 1025, "b" * 4097):
            with self.subTest(length=len(prompt)):
                self.native(prompt, rejected=True)

    def test_invalid_files(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp)
            self.native("synthetic-marker", rejected=True, directory=bad)
            for filename in ("tokenizer_config.json", "vocab.json"):
                (bad / filename).symlink_to((self.directory / filename).resolve())
            for merges in ("bad header\n", "#version: 0.2\n", "#version: 0.2\nmalformed\n"):
                (bad / "merges.txt").write_text(merges)
                self.native("synthetic-marker", rejected=True, directory=bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "directory", "references"):
        parser.add_argument(name, type=Path)
    for key, value in vars(parser.parse_args()).items():
        setattr(TokenizerTest, key, value.resolve(strict=True))
    unittest.main(argv=[__file__], verbosity=2)

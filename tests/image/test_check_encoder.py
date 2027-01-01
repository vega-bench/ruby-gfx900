import unittest

import torch

from check_encoder import active_tokens, compare


class EncoderChecks(unittest.TestCase):
    def test_right_padding(self):
        ids = torch.arange(512)[None, :]
        mask = ids < 2
        self.assertEqual(active_tokens(ids, mask), {"input_ids": [0, 1], "attention_mask": [1, 1]})
        self.assertEqual(len(active_tokens(ids, ~torch.zeros_like(mask))["input_ids"]), 512)
        for invalid in (ids < 0, ids > 0, ids != 1):
            with self.assertRaises(ValueError):
                active_tokens(ids, invalid)
        ids[0, 0] = 151936
        with self.assertRaises(ValueError):
            active_tokens(ids, mask)

    def test_global_and_per_token_limits(self):
        a = torch.ones(2, 2560, dtype=torch.float32)
        self.assertTrue(compare(a, a, 2)["passed"])
        self.assertFalse(compare(a, a * 1.001, 2)["passed"])
        b = a.clone()
        b[0, 0] += 0.0001
        self.assertFalse(compare(a, b, 2)["passed"])
        a[1] *= 1e-7
        b = a.clone()
        b[1] *= -1
        self.assertFalse(compare(a, b, 2)["passed"])

    def test_invalid_rows(self):
        a = torch.ones(2, 2560)
        for b in (a.double(), a[:, :-1], a * 0, a * float("nan"), a * float("inf")):
            with self.assertRaises(ValueError):
                compare(a, b, 2)


if __name__ == "__main__":
    unittest.main()

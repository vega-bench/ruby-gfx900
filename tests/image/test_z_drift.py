"""Tiny synthetic arrays exercise the Euler comparison without checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import check_z_drift as drift


class DriftTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.roots = [Path(tmp.name) / key for key in ("reference", "native")]
        self.data = {}
        sigmas = [1 - j / 8 for j in range(9)] + [0]
        for index, root in enumerate(self.roots):
            root.mkdir()
            meta = dict(family="z", revision=drift.REVISION, case=0, seed=17,
                        sigmas=sigmas, timesteps=[s * 1000 for s in sigmas[:-1]], forwards=9)
            (root / "complete.json").write_text(json.dumps(meta))
            self.data[root, "initial"] = np.zeros(2, dtype=np.float32)
            for i in range(9):
                self.data[root, f"prediction-{i:02}"] = np.full(2, index + 1, dtype=np.float32)
                self.data[root, f"latent-{i:02}"] = np.full(
                    2, min(i + 1, 8) * (index + 1) / 8, dtype=np.float32)
        mock = patch.object(drift, "read", side_effect=lambda root, name: self.data[root, name])
        mock.start()
        self.addCleanup(mock.stop)

    def test_independent_trajectories_and_terminal_noop(self):
        rows = drift.diagnose(*self.roots)
        self.assertIsNone(rows[0]["amplification"])
        self.assertEqual(rows[1]["amplification"], 2)
        self.assertEqual(rows[8]["increment_norm"], 0)

    def test_changed_terminal_latent(self):
        self.data[self.roots[1], "latent-08"][0] += 1
        with self.assertRaisesRegex(ValueError, "step 8"):
            drift.diagnose(*self.roots)

    def test_changed_sign(self):
        self.data[self.roots[0], "prediction-07"] *= -1
        with self.assertRaisesRegex(ValueError, "step 7"):
            drift.diagnose(*self.roots)

    def test_changed_initial(self):
        self.data[self.roots[1], "initial"][0] = 1
        with self.assertRaisesRegex(ValueError, "noise"):
            drift.diagnose(*self.roots)


if __name__ == "__main__":
    unittest.main()

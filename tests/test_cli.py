"""End-to-end test of the command-line entry point (synthetic part only)."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from ucb_vs_linucb.cli import main

FIXTURE = os.path.join(os.path.dirname(__file__), "golden", "synthetic_s2_r300.npz")


class CliTest(unittest.TestCase):
    def test_synthetic_run_reproduces_golden_master(self):
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            summary = main(["--seeds", "2", "--rounds", "300", "--skip-movielens", "--no-figures",
                            "--save-arrays", "--quiet", "--output-dir", out])
            arrays = dict(np.load(os.path.join(out, "results", "results.npz")))
            with open(os.path.join(out, "results", "summary.json"), encoding="utf-8") as f:
                written = json.load(f)

        expected = dict(np.load(FIXTURE))
        self.assertEqual(set(arrays), set(expected))
        for key in expected:
            with self.subTest(key=key):
                self.assertTrue(np.array_equal(arrays[key], expected[key]))

        self.assertEqual(written, summary)
        self.assertNotIn("movielens", summary)
        finals = [expected[f"exp2/LinUCB/{seed}"][-1] for seed in range(2)]
        self.assertEqual(summary["contextual"]["LinUCB"]["mean"], float(np.mean(finals)))
        self.assertEqual(summary["beta_t_seed0"]["last"], float(expected["beta/0"][-1]))


if __name__ == "__main__":
    unittest.main()

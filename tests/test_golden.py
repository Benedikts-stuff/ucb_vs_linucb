"""Golden-master test for the synthetic experiments.

``golden/synthetic_s2_r300.npz`` was recorded by running the original,
pre-refactoring notebook code (2 seeds x 300 rounds). The refactored package
must reproduce every array bit for bit; no tolerance is applied because a
single flipped ``argmax`` changes the rest of a run.

The fixture was recorded with Python 3.12, NumPy 2.1.0 and Apple Accelerate
BLAS on macOS. LinUCB relies on ``np.linalg.inv``/``det`` and matrix products,
so on a different BLAS build last-bit differences can flip a decision and
make this test fail even though the code is correct. The UCB arrays do not
use linear algebra and are compared in a separate test.
"""

import os
import unittest

import numpy as np

from ucb_vs_linucb.experiments import (
    run_contextual_experiment,
    run_noncontextual_experiment,
)
from ucb_vs_linucb.simulation import make_synthetic_problem

FIXTURE = os.path.join(os.path.dirname(__file__), "golden", "synthetic_s2_r300.npz")
N_SEEDS, N_ROUNDS = 2, 300


def _run_all():
    problem = make_synthetic_problem(n_arms=20, dim=30, seed=42)
    noncontextual = run_noncontextual_experiment(problem, N_SEEDS, N_ROUNDS, progress=False)
    contextual, betas = run_contextual_experiment(problem, N_SEEDS, N_ROUNDS, progress=False)
    arrays = {"arm_means": problem.arm_means, "true_theta": problem.true_theta}
    for name, results in (("exp1", noncontextual), ("exp2", contextual)):
        for algorithm, runs in results.items():
            for seed, run in enumerate(runs):
                arrays[f"{name}/{algorithm}/{seed}"] = np.asarray(run)
    for seed, beta in enumerate(betas):
        arrays[f"beta/{seed}"] = np.asarray(beta)
    return arrays


class GoldenMasterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = dict(np.load(FIXTURE))
        cls.actual = _run_all()

    def assert_identical(self, keys):
        for key in keys:
            with self.subTest(key=key):
                self.assertTrue(np.array_equal(self.expected[key], self.actual[key]),
                                f"{key} differs from the golden master")

    def test_same_keys(self):
        self.assertEqual(set(self.expected), set(self.actual))

    def test_problem_and_ucb_identical(self):
        keys = [k for k in self.expected if k in ("arm_means", "true_theta") or "/UCB/" in k]
        self.assert_identical(keys)

    def test_linucb_and_beta_identical(self):
        keys = [k for k in self.expected if "/LinUCB/" in k or k.startswith("beta/")]
        self.assert_identical(keys)


if __name__ == "__main__":
    unittest.main()

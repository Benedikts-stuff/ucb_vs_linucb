"""Regression test for the MovieLens replay experiment (needs ``data/``).

The expected values are seeds 0 and 1 of the full 20-seed run recorded with
the original, pre-refactoring notebook code: the final cumulative average
reward and the number of retained events per run. They pin the whole path
from ``load_movielens`` through ``run_movielens_experiment``: the data
preparation, UCB's ``delta = 0.01``, LinUCB's settings and the order in which
the two algorithms consume the random stream within a seed.

Only aggregate scalars are stored, no per-event data from the dataset. As in
the golden-master test, the LinUCB values were recorded with NumPy 2.1.0 and
Apple Accelerate BLAS on macOS and can differ on other BLAS builds.
"""

import os
import unittest

from ucb_vs_linucb.experiments import run_movielens_experiment

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# seed -> (final cumulative average reward, retained events)
EXPECTED = {
    "UCB": {0: (0.8315992292870905, 2595), 1: (0.840495547812621, 2583)},
    "LinUCB": {0: (0.8254326561324304, 2658), 1: (0.844100580270793, 2585)},
}


@unittest.skipUnless(os.path.exists(os.path.join(DATA_DIR, "ratings.dat")), "MovieLens 1M not in data/")
class MovieLensExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ucb_vs_linucb.movielens import load_movielens

        df, feature_cols = load_movielens(DATA_DIR, top_k=20)
        cls.results = run_movielens_experiment(df, feature_cols, n_seeds=2, n_arms=20, progress=False)

    def check(self, algorithm):
        for seed, (final, retained) in EXPECTED[algorithm].items():
            with self.subTest(seed=seed):
                run = self.results[algorithm][seed]
                self.assertEqual(len(run), retained)
                self.assertEqual(float(run[-1]), final)

    def test_ucb(self):
        self.check("UCB")

    def test_linucb(self):
        self.check("LinUCB")


if __name__ == "__main__":
    unittest.main()

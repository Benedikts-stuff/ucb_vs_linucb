"""Tests for the offline replay evaluator."""

import os
import unittest

import numpy as np
import pandas as pd

from ucb_vs_linucb.bandits import UCB, LinUCB
from ucb_vs_linucb.simulation import run_offline_replay

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def reference_replay(bandit, df, feature_cols):
    """The original row-by-row implementation (pandas ``iterrows``)."""
    df_shuffled = df.sample(frac=1).reset_index(drop=True)
    history_rewards = []
    for _, row in df_shuffled.iterrows():
        logged_arm = int(row['Arm'])
        logged_reward = row['Reward']
        context = row[feature_cols].values.astype(float)
        chosen_arm = bandit.select_arm(context)
        if chosen_arm == logged_arm:
            bandit.update(chosen_arm, logged_reward, context)
            history_rewards.append(logged_reward)
    return np.cumsum(history_rewards) / (np.arange(len(history_rewards)) + 1)


def make_log(n_rows=1500, n_arms=5, seed=123):
    """A small logged dataset shaped like the MovieLens one (mixed column dtypes)."""
    rng = np.random.default_rng(seed)
    gender = rng.integers(0, 2, n_rows)
    age = rng.integers(0, 3, n_rows)
    df = pd.DataFrame({
        'UserID': rng.integers(1, 100, n_rows),
        'Rating': rng.integers(1, 6, n_rows),
        'Zip-code': [f"{z:05d}" for z in rng.integers(0, 99999, n_rows)],
        'Arm': rng.integers(0, n_arms, n_rows),
        'Gender_F': (gender == 0).astype(float),
        'Gender_M': (gender == 1).astype(float),
        'Age_1': (age == 0).astype(float),
        'Age_18': (age == 1).astype(float),
        'Age_25': (age == 2).astype(float),
    })
    df['Reward'] = (df['Rating'] >= 4).astype(float)
    return df, ['Gender_F', 'Gender_M', 'Age_1', 'Age_18', 'Age_25']


class ReplayEquivalenceTest(unittest.TestCase):
    def check(self, make_bandit, df, feature_cols, seeds=(0, 1)):
        for seed in seeds:
            with self.subTest(seed=seed):
                np.random.seed(seed)
                expected = reference_replay(make_bandit(), df, feature_cols)
                state_after_reference = np.random.get_state()[1].copy()
                np.random.seed(seed)
                actual = run_offline_replay(make_bandit(), df, feature_cols)
                self.assertTrue(np.array_equal(expected, actual))
                self.assertTrue(np.array_equal(state_after_reference, np.random.get_state()[1]))

    def test_ucb_matches_reference(self):
        df, cols = make_log()
        self.check(lambda: UCB(5, 0.01), df, cols)

    def test_linucb_matches_reference(self):
        df, cols = make_log()
        self.check(lambda: LinUCB(5, len(cols), S=10.0), df, cols)

    def test_only_matching_rows_are_kept(self):
        df, cols = make_log(n_rows=200)

        class Always(UCB):
            def select_arm(self, context=None):
                return 2

        np.random.seed(0)
        curve = run_offline_replay(Always(5, 0.01), df, cols)
        rewards = df.loc[df['Arm'] == 2, 'Reward']
        self.assertEqual(len(curve), len(rewards))
        self.assertAlmostEqual(curve[-1], rewards.mean())

    @unittest.skipUnless(os.path.exists(os.path.join(DATA_DIR, "ratings.dat")), "MovieLens 1M not in data/")
    def test_matches_reference_on_movielens_sample(self):
        from ucb_vs_linucb.movielens import load_movielens
        df, cols = load_movielens(DATA_DIR)
        np.random.seed(0)
        sample = df.sample(n=3000).reset_index(drop=True)
        self.check(lambda: UCB(20, 0.01), sample, cols, seeds=(0,))
        self.check(lambda: LinUCB(20, len(cols), S=10.0), sample, cols, seeds=(0,))


if __name__ == "__main__":
    unittest.main()

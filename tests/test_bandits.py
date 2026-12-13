"""Unit tests for the UCB and LinUCB implementations."""

import unittest

import numpy as np

from ucb_vs_linucb.bandits import UCB, Bandit, LinUCB


class UCBTest(unittest.TestCase):
    def test_pulls_every_arm_once_first(self):
        bandit = UCB(n_arms=5, delta=0.01)
        chosen = []
        for _ in range(5):
            arm = bandit.select_arm()
            chosen.append(arm)
            bandit.update(arm, 0.0)
        self.assertEqual(chosen, [0, 1, 2, 3, 4])

    def test_prefers_arm_with_higher_mean_after_equal_pulls(self):
        bandit = UCB(n_arms=3, delta=0.01)
        for _ in range(10):
            for arm, reward in enumerate((0.1, 0.9, 0.5)):
                bandit.update(arm, reward)
        self.assertEqual(bandit.select_arm(), 1)


class LinUCBTest(unittest.TestCase):
    def test_update_matches_ridge_statistics(self):
        dim, lam = 4, 2.0
        bandit = LinUCB(n_arms=3, dim=dim, lambda_reg=lam)
        x = np.array([0.5, -1.0, 2.0, 0.25])
        bandit.update(1, 0.7, x)
        np.testing.assert_allclose(bandit.V[1], lam * np.eye(dim) + np.outer(x, x))
        np.testing.assert_allclose(bandit.B[1], 0.7 * x)
        np.testing.assert_allclose(bandit.V_inv[1], np.linalg.inv(bandit.V[1]))
        np.testing.assert_allclose(bandit.V[0], lam * np.eye(dim))
        np.testing.assert_allclose(bandit.B[0], np.zeros(dim))

    def test_initial_beta(self):
        lam, S, delta = 1.0, 1.0, 0.01
        bandit = LinUCB(n_arms=20, dim=30, lambda_reg=lam, delta=delta, S=S, track_beta=True)
        bandit.select_arm(np.ones(30) / np.sqrt(30))
        expected = np.sqrt(lam) * S + np.sqrt(2 * np.log(1 / delta))
        self.assertAlmostEqual(bandit.beta_t, expected, places=5)

    def test_beta_is_not_tracked_by_default(self):
        bandit = LinUCB(n_arms=3, dim=2)
        bandit.select_arm(np.array([1.0, 0.0]))
        self.assertIsNone(bandit.beta_t)

    def test_beta_does_not_change_the_choice(self):
        rng = np.random.default_rng(0)
        tracked = LinUCB(n_arms=5, dim=3, S=10.0, track_beta=True)
        plain = LinUCB(n_arms=5, dim=3)
        for _ in range(200):
            x = rng.normal(size=3)
            arm = tracked.select_arm(x)
            self.assertEqual(arm, plain.select_arm(x))
            reward = float(rng.random())
            tracked.update(arm, reward, x)
            plain.update(arm, reward, x)

    def test_learns_linear_reward(self):
        theta = np.array([[1.0, 0.0], [0.0, 1.0]])
        bandit = LinUCB(n_arms=2, dim=2)
        rng = np.random.default_rng(1)
        for _ in range(300):
            x = rng.normal(size=2)
            arm = bandit.select_arm(x)
            bandit.update(arm, float(theta[arm] @ x), x)
        self.assertEqual(bandit.select_arm(np.array([1.0, 0.0])), 0)
        self.assertEqual(bandit.select_arm(np.array([0.0, 1.0])), 1)

    def test_bandit_is_abstract(self):
        with self.assertRaises(TypeError):
            Bandit(3)


if __name__ == "__main__":
    unittest.main()

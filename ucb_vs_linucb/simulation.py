"""Synthetic bandit environments and the offline replay evaluator.

Synthetic setting
-----------------
Every round draws a context ``x_t`` uniformly from the unit sphere in
``R^dim`` (a standard normal vector, normalised). The expected reward of arm
``a`` is either

* non-contextual: a fixed mean ``mu_a`` that ignores ``x_t``, or
* contextual: ``(x_t . theta_a + 1) / 2`` with a unit-norm ``theta_a``.

The observed reward adds Gaussian noise ``N(0, 0.1^2)``. Regret is measured
against the arm with the highest expected reward in that round.

Offline replay
--------------
:func:`run_offline_replay` evaluates a policy on logged data by rejection
sampling: the log is shuffled, and a row only counts (and only updates the
policy) when the policy picks the arm that was logged in that row.

All randomness comes from NumPy's global random state (``np.random``), so a
run is fully determined by the seed set before it and by the order of calls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .bandits import Bandit

REWARD_NOISE_STD = 0.1
BEST_ARM_MEAN = 0.95


@dataclass(frozen=True)
class SyntheticProblem:
    """Parameters of the synthetic bandit problems.

    Attributes
    ----------
    arm_means : ndarray of shape (n_arms,)
        Expected rewards in the non-contextual setting.
    best_arm : int
        Index of the arm whose mean is set to ``BEST_ARM_MEAN``.
    true_theta : ndarray of shape (n_arms, dim)
        Unit-norm parameter vectors of the contextual setting.
    """

    arm_means: NDArray[np.float64]
    best_arm: int
    true_theta: NDArray[np.float64]

    @property
    def n_arms(self) -> int:
        return len(self.arm_means)

    @property
    def dim(self) -> int:
        return self.true_theta.shape[1]


def make_synthetic_problem(n_arms: int = 20, dim: int = 30, seed: int = 42) -> SyntheticProblem:
    """Draw the arm means and parameter vectors of the synthetic problems.

    Arm means are drawn from ``U(0.1, 0.8)``, then one arm is raised to
    ``BEST_ARM_MEAN``. That arm is drawn with ``np.random.randint(1, n_arms)``,
    so index 0 is never the best arm. Each ``theta_a`` is a standard normal
    vector normalised to unit length.

    Note: this reseeds the global NumPy random state with ``seed``.
    """
    np.random.seed(seed)
    arm_means = np.random.uniform(0.1, 0.8, n_arms)
    best_arm = np.random.randint(1, n_arms)
    arm_means[best_arm] = BEST_ARM_MEAN

    true_theta_raw = [np.random.normal(0, 1, dim) for _ in range(n_arms)]
    true_theta = np.array([theta / np.linalg.norm(theta) for theta in true_theta_raw])
    return SyntheticProblem(arm_means=arm_means, best_arm=best_arm, true_theta=true_theta)


def run_synthetic_experiment(
    bandit: Bandit,
    problem: SyntheticProblem,
    n_rounds: int,
    contextual: bool,
    log_beta: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Run one bandit for ``n_rounds`` rounds on a synthetic problem.

    A context is drawn in every round, also in the non-contextual setting, so
    both settings consume the random stream in the same way.

    Parameters
    ----------
    bandit : Bandit
        Fresh bandit instance.
    problem : SyntheticProblem
        Arm means and parameter vectors.
    n_rounds : int
        Number of rounds.
    contextual : bool
        Use the contextual reward model instead of the fixed arm means.
    log_beta : bool
        Record ``bandit.beta_t`` after every round (requires a
        :class:`~ucb_vs_linucb.bandits.LinUCB` with ``track_beta=True``).

    Returns
    -------
    regret : ndarray of shape (n_rounds,)
        Cumulative regret after each round.
    beta : ndarray of shape (n_rounds,) or None
        The logged ``beta_t`` values, or ``None`` if ``log_beta`` is False.
    """
    if log_beta and getattr(bandit, "track_beta", False) is not True:
        raise ValueError("log_beta=True requires a LinUCB bandit with track_beta=True")

    regret_history = np.zeros(n_rounds)
    beta_history = np.zeros(n_rounds)
    cumulative_regret = 0

    for t in range(n_rounds):
        noise = np.random.normal(0, 1, problem.dim)
        context = noise / np.linalg.norm(noise)
        if contextual:
            expected_rewards = [(np.dot(context, problem.true_theta[a]) + 1.0) / 2.0
                                for a in range(problem.n_arms)]
        else:
            expected_rewards = problem.arm_means

        optimal_reward = np.max(expected_rewards)

        chosen_arm = bandit.select_arm(context)

        noise = np.random.normal(0, REWARD_NOISE_STD)
        observed_reward = expected_rewards[chosen_arm] + noise

        bandit.update(chosen_arm, observed_reward, context)

        instant_regret = optimal_reward - expected_rewards[chosen_arm]
        cumulative_regret += instant_regret
        regret_history[t] = cumulative_regret
        if log_beta:
            beta_history[t] = bandit.beta_t

    return regret_history, (beta_history if log_beta else None)


def run_offline_replay(bandit: Bandit, df: pd.DataFrame, feature_cols: list[str]) -> NDArray[np.float64]:
    """Evaluate a bandit on logged data with the replay method.

    The rows of ``df`` are shuffled with the global NumPy random state. For each
    row the bandit picks an arm for the row's context. If it matches the logged
    arm, the logged reward is recorded and fed back to the bandit; otherwise the
    row is skipped.

    Parameters
    ----------
    bandit : Bandit
        Fresh bandit instance.
    df : DataFrame
        Logged events with columns ``Arm``, ``Reward`` and ``feature_cols``.
    feature_cols : list of str
        Columns that form the context vector.

    Returns
    -------
    ndarray of shape (n_retained,)
        Cumulative average reward over the retained events.
    """
    shuffled = df.sample(frac=1).reset_index(drop=True)
    logged_arms = shuffled['Arm'].to_numpy(dtype=int)
    logged_rewards = shuffled['Reward'].to_numpy(dtype=float)
    contexts = np.ascontiguousarray(shuffled[feature_cols].to_numpy(dtype=float))

    history_rewards = []

    for logged_arm, logged_reward, context in zip(logged_arms, logged_rewards, contexts):
        chosen_arm = bandit.select_arm(context)

        if chosen_arm == logged_arm:
            bandit.update(chosen_arm, logged_reward, context)
            history_rewards.append(logged_reward)

    return np.cumsum(history_rewards) / (np.arange(len(history_rewards)) + 1)

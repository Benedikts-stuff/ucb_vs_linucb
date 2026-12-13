"""Bandit algorithms: UCB and disjoint LinUCB.

Both algorithms follow the same interface: ``select_arm`` returns the index of
the arm to pull and ``update`` feeds back the observed reward.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class Bandit(ABC):
    """Common interface of all bandit algorithms.

    Parameters
    ----------
    n_arms : int
        Number of arms.
    """

    def __init__(self, n_arms: int) -> None:
        self.n_arms = n_arms

    @abstractmethod
    def select_arm(self, context: NDArray[np.float64] | None = None) -> int:
        """Return the index of the arm to pull in the current round."""

    @abstractmethod
    def update(self, arm: int, reward: float, context: NDArray[np.float64] | None = None) -> None:
        """Record the reward observed after pulling ``arm``."""


class UCB(Bandit):
    """Classic UCB with a fixed confidence level.

    Every arm is pulled once first. Afterwards the arm with the largest index
    ``mean_a + sqrt(2 log(1 / delta) / n_a)`` is chosen. The context is
    ignored.

    Parameters
    ----------
    n_arms : int
        Number of arms.
    delta : float
        Confidence parameter of the exploration bonus.
    """

    def __init__(self, n_arms: int, delta: float) -> None:
        super().__init__(n_arms)
        self.delta = delta
        self.pulls = np.zeros(n_arms)
        self.rewards = np.zeros(n_arms)

    def select_arm(self, context: NDArray[np.float64] | None = None) -> int:
        if np.any(self.pulls == 0):
            return int(np.argmin(self.pulls))

        empirical_mean = self.rewards / self.pulls
        confidence_bound = np.sqrt((2 * np.log(1 / self.delta)) / self.pulls)

        ucb_values = empirical_mean + confidence_bound
        return int(np.argmax(ucb_values))

    def update(self, arm: int, reward: float, context: NDArray[np.float64] | None = None) -> None:
        self.pulls[arm] += 1
        self.rewards[arm] += reward


class LinUCB(Bandit):
    """Disjoint LinUCB: one ridge-regression model per arm.

    Arm ``a`` keeps ``V_a = lambda I + sum x x^T`` and ``b_a = sum r x``. Its
    score for context ``x`` is::

        x^T theta_hat_a + alpha * sqrt(x^T V_a^{-1} x),  theta_hat_a = V_a^{-1} b_a

    The exploration weight is the constant ``alpha`` in every round.

    With ``track_beta=True`` the algorithm also computes the theoretical
    confidence radius ``beta_t`` (see :meth:`theoretical_beta`) in each call to
    :meth:`select_arm` and stores it in :attr:`beta_t`. This value is a
    diagnostic only: it does not enter the arm scores. ``delta`` and ``S`` only
    affect ``beta_t`` and therefore have no influence on the chosen arms.

    Parameters
    ----------
    n_arms : int
        Number of arms.
    dim : int
        Dimension of the context vectors.
    lambda_reg : float
        Ridge regularisation ``lambda``.
    delta : float
        Confidence level used for ``beta_t``.
    S : float
        Assumed bound on ``||theta_a||`` used for ``beta_t``.
    alpha : float
        Exploration weight used for arm selection.
    track_beta : bool
        Compute ``beta_t`` in every round (costs one determinant per arm).
    """

    def __init__(
        self,
        n_arms: int,
        dim: int,
        lambda_reg: float = 1.0,
        delta: float = 0.01,
        S: float = 1.0,
        alpha: float = 1.0,
        track_beta: bool = False,
    ) -> None:
        super().__init__(n_arms)
        self.dim = dim
        self.lambda_reg = lambda_reg
        self.alpha = alpha
        self.delta = delta
        self.S = S
        self.track_beta = track_beta
        self.beta_t: float | None = None

        self.V = np.array([lambda_reg * np.eye(dim) for _ in range(n_arms)])
        self.V_inv = np.array([np.linalg.inv(self.V[i]) for i in range(n_arms)])
        self.B = np.zeros((n_arms, dim))

    def theoretical_beta(self) -> float:
        """Return the theoretical confidence radius for the current statistics.

        ``sqrt(lambda) S + sqrt(2 log(1/delta) + sum_a log(det V_a / lambda^d))``
        """
        term1 = 2 * np.log(1.0 / self.delta)

        log_det_sum = 0
        for a in range(self.n_arms):
            det_a = np.linalg.det(self.V[a] + 1e-8 * np.eye(self.dim))
            log_det_sum += np.log(det_a / (self.lambda_reg ** self.dim))

        return np.sqrt(self.lambda_reg) * self.S + np.sqrt(term1 + log_det_sum)

    def select_arm(self, context: NDArray[np.float64]) -> int:
        if self.track_beta:
            self.beta_t = self.theoretical_beta()

        ucb_values = np.zeros(self.n_arms)
        for a in range(self.n_arms):
            theta_hat = self.V_inv[a] @ self.B[a]
            variance = context.T @ self.V_inv[a] @ context
            ucb_values[a] = np.dot(context, theta_hat) + self.alpha * np.sqrt(variance)

        return int(np.argmax(ucb_values))

    def update(self, arm: int, reward: float, context: NDArray[np.float64]) -> None:
        self.V[arm] += np.outer(context, context)
        self.B[arm] += reward * context
        self.V_inv[arm] = np.linalg.inv(self.V[arm])

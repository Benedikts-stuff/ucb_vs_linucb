"""The three experiments of the study.

Each experiment repeats a run for seeds ``0..n_seeds-1`` and calls
``np.random.seed(seed)`` once per seed. Within a seed the algorithms run one
after the other on the same random stream, in a fixed order:

* non-contextual synthetic: UCB, then LinUCB
* contextual synthetic: LinUCB (with ``beta_t`` logging), then UCB
* MovieLens replay: UCB, then LinUCB (each shuffles the log once)

Changing this order changes the results.

Hyperparameters
---------------
* UCB: ``delta = 1 / n_rounds**2`` on synthetic data, ``delta = 0.01`` on
  MovieLens.
* LinUCB: ``lambda = 1`` and exploration weight ``alpha = 1`` everywhere.
  ``delta`` (``1 / n_rounds`` synthetic, ``0.01`` MovieLens) and ``S`` (1
  synthetic, 10 MovieLens) only enter the diagnostic radius ``beta_t``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from tqdm import tqdm

from .bandits import UCB, LinUCB
from .simulation import SyntheticProblem, run_offline_replay, run_synthetic_experiment

Results = dict[str, list[NDArray[np.float64]]]
"""Mapping algorithm name -> one result curve per seed."""

SYNTHETIC_S = 1.0
MOVIELENS_S = 10.0
MOVIELENS_DELTA = 0.01


def run_noncontextual_experiment(
    problem: SyntheticProblem, n_seeds: int, n_rounds: int, progress: bool = True
) -> Results:
    """Cumulative regret of UCB and LinUCB when rewards ignore the context."""
    n_arms, dim = problem.n_arms, problem.dim
    results: Results = {'UCB': [], 'LinUCB': []}
    for seed in tqdm(range(n_seeds), disable=not progress):
        np.random.seed(seed)
        ucb = UCB(n_arms, 1/n_rounds**2)
        linucb = LinUCB(n_arms, dim, delta=1/n_rounds, S=SYNTHETIC_S)

        results['UCB'].append(run_synthetic_experiment(ucb, problem, n_rounds, contextual=False)[0])
        results['LinUCB'].append(run_synthetic_experiment(linucb, problem, n_rounds, contextual=False)[0])
    return results


def run_contextual_experiment(
    problem: SyntheticProblem, n_seeds: int, n_rounds: int, progress: bool = True
) -> tuple[Results, list[NDArray[np.float64]]]:
    """Cumulative regret of UCB and LinUCB with linear contextual rewards.

    Returns
    -------
    results : Results
        Cumulative regret curves.
    beta_histories : list of ndarray
        LinUCB's theoretical radius ``beta_t`` per round, one array per seed.
    """
    n_arms, dim = problem.n_arms, problem.dim
    results: Results = {'UCB': [], 'LinUCB': []}
    beta_histories = []
    for seed in tqdm(range(n_seeds), disable=not progress):
        np.random.seed(seed)
        ucb = UCB(n_arms, 1/n_rounds**2)
        linucb = LinUCB(n_arms, dim, delta=1/n_rounds, S=SYNTHETIC_S, track_beta=True)

        regret, beta = run_synthetic_experiment(linucb, problem, n_rounds, contextual=True, log_beta=True)
        beta_histories.append(beta)
        results['UCB'].append(run_synthetic_experiment(ucb, problem, n_rounds, contextual=True)[0])
        results['LinUCB'].append(regret)
    return results, beta_histories


def run_movielens_experiment(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_seeds: int,
    n_arms: int = 20,
    delta: float = MOVIELENS_DELTA,
    progress: bool = True,
) -> Results:
    """Cumulative average reward of UCB and LinUCB under offline replay."""
    dim = len(feature_cols)
    results: Results = {'UCB': [], 'LinUCB': []}
    for seed in tqdm(range(n_seeds), disable=not progress):
        np.random.seed(seed)
        ucb = UCB(n_arms, delta)
        linucb = LinUCB(n_arms, dim, S=MOVIELENS_S, alpha=1.0)

        results['UCB'].append(run_offline_replay(ucb, df, feature_cols))
        results['LinUCB'].append(run_offline_replay(linucb, df, feature_cols))
    return results


def final_value_stats(results: Results) -> dict[str, dict[str, float]]:
    """Mean and std (np.std, ddof=0) over seeds of the last value of each run."""
    return {
        algorithm: {
            'mean': float(np.mean([run[-1] for run in runs])),
            'std': float(np.std([run[-1] for run in runs])),
        }
        for algorithm, runs in results.items()
    }


def results_to_arrays(
    problem: SyntheticProblem,
    results_noncontextual: Results,
    results_contextual: Results,
    beta_histories: list[NDArray[np.float64]],
    results_movielens: Results | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Flatten all curves into ``{'exp1/UCB/0': array, ...}`` for ``np.savez``.

    Keys: ``exp1`` non-contextual, ``exp2`` contextual, ``exp3`` MovieLens,
    ``beta/<seed>``, plus ``arm_means`` and ``true_theta``.
    """
    experiments = [('exp1', results_noncontextual), ('exp2', results_contextual)]
    if results_movielens is not None:
        experiments.append(('exp3', results_movielens))
    arrays = {}
    for name, results in experiments:
        for algorithm, runs in results.items():
            for seed, run in enumerate(runs):
                arrays[f'{name}/{algorithm}/{seed}'] = np.asarray(run)
    for seed, beta in enumerate(beta_histories):
        arrays[f'beta/{seed}'] = np.asarray(beta)
    arrays['arm_means'] = problem.arm_means
    arrays['true_theta'] = problem.true_theta
    return arrays

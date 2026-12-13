import numpy as np
from tqdm import tqdm

from .bandits import UCB, LinUCB
from .simulation import run_offline_replay, run_synthetic_experiment


def run_noncontextual_experiment(arm_means, true_theta, n_seeds, n_rounds, n_arms=20, dim=30):
    L_SYNTH = 1.0
    S_SYNTH = 1.0
    results = {'UCB': [], 'LinUCB': []}
    for s in tqdm(range(n_seeds)):
        np.random.seed(s)
        ucb = UCB(n_arms, 1/n_rounds**2)
        linucb = LinUCB(n_arms, dim, delta=1/n_rounds, L=L_SYNTH, S=S_SYNTH, use_theoretical_beta=True)

        results['UCB'].append(run_synthetic_experiment(ucb, n_rounds, dim, n_arms, arm_means=arm_means, true_theta=true_theta, is_contextual=False))
        results['LinUCB'].append(run_synthetic_experiment(linucb, n_rounds, dim, n_arms, arm_means=arm_means, true_theta=true_theta, is_contextual=False))
    return results


def run_contextual_experiment(arm_means, true_theta, n_seeds, n_rounds, n_arms=20, dim=30):
    L_SYNTH = 1.0
    S_SYNTH = 1.0
    results = {'UCB': [], 'LinUCB': []}
    results_beta = []
    for s in tqdm(range(n_seeds)):
        np.random.seed(s)
        ucb = UCB(n_arms, 1/n_rounds**2)
        linucb = LinUCB(n_arms, dim, delta=1/n_rounds, L=L_SYNTH, S=S_SYNTH, use_theoretical_beta=True)

        history, beta = run_synthetic_experiment(linucb, n_rounds, dim, n_arms, arm_means=arm_means, true_theta=true_theta, log_beta=True, is_contextual=True)
        results_beta.append(beta)
        results['UCB'].append(run_synthetic_experiment(ucb, n_rounds, dim, n_arms, arm_means=arm_means, true_theta=true_theta, is_contextual=True))
        results['LinUCB'].append(history)
    return results, results_beta


def run_movielens_experiment(df, feature_cols, n_seeds, n_arms=20, delta=0.01):
    d_context = len(feature_cols)
    results = {'UCB': [], 'LinUCB': []}
    for s in tqdm(range(n_seeds)):
        np.random.seed(s)
        ucb = UCB(n_arms, delta)
        linucb = LinUCB(n_arms, d_context, S=10, L=1, alpha=1.0)

        results['UCB'].append(run_offline_replay(ucb, df, feature_cols))
        results['LinUCB'].append(run_offline_replay(linucb, df, feature_cols))
    return results

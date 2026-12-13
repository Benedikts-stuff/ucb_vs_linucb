import numpy as np


def make_synthetic_problem(n_arms=20, dim=30, seed=42):
    np.random.seed(seed)
    arm_means = np.random.uniform(0.1, 0.8, n_arms)
    best_arm_idx = np.random.randint(1, n_arms)
    arm_means[best_arm_idx] = 0.95 

    true_theta_raw = [np.random.normal(0, 1, dim) for _ in range(n_arms)]
    true_theta = [theta / np.linalg.norm(theta) for theta in true_theta_raw]
    return arm_means, best_arm_idx, true_theta


def run_synthetic_experiment(bandit, n_rounds, d, k, arm_means, true_theta, is_contextual=True, log_beta=False):
    regret_history = np.zeros(n_rounds)
    beta_history = np.zeros(n_rounds)
    cumulative_regret = 0

    for t in range(n_rounds):
        if is_contextual:
            noise = np.random.normal(0, 1, d)
            context = noise / np.linalg.norm(noise)
            
            expected_rewards = [(np.dot(context, true_theta[a]) + 1.0) / 2.0 for a in range(k)]
        else:
            noise = np.random.normal(0, 1, d)
            context = noise / np.linalg.norm(noise)
            
            expected_rewards = arm_means
            
        optimal_reward = np.max(expected_rewards)
        
        chosen_arm = bandit.select_arm(context)
        
        noise = np.random.normal(0, 0.1)
        observed_reward = expected_rewards[chosen_arm] + noise
        
        bandit.update(chosen_arm, observed_reward, context)
        
        instant_regret = optimal_reward - expected_rewards[chosen_arm]
        cumulative_regret += instant_regret
        regret_history[t] = cumulative_regret
        if log_beta:
            beta_history[t] = bandit.beta_t
    if log_beta:  
        return regret_history, beta_history

    return regret_history


def run_offline_replay(bandit, df, feature_cols):
    df_shuffled = df.sample(frac=1).reset_index(drop=True)
    
    history_rewards = []
    
    for idx, row in df_shuffled.iterrows():
        logged_arm = int(row['Arm'])
        logged_reward = row['Reward']
        context = row[feature_cols].values.astype(float)
        
        chosen_arm = bandit.select_arm(context)
        
        if chosen_arm == logged_arm:
            bandit.update(chosen_arm, logged_reward, context)
            history_rewards.append(logged_reward)
            
    return np.cumsum(history_rewards) / (np.arange(len(history_rewards)) + 1)

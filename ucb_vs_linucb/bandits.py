import numpy as np


class Bandit:
    def __init__(self, n_arms):
        self.n_arms = n_arms
        
    def select_arm(self, context=None):
        raise NotImplementedError
        
    def update(self, arm, reward, context=None):
        raise NotImplementedError


class UCB(Bandit):
    def __init__(self, n_arms, delta):
        super().__init__(n_arms)
        self.delta = delta
        self.pulls = np.zeros(n_arms)
        self.rewards = np.zeros(n_arms)
        self.t = 0
        
    def select_arm(self, context=None):
        self.t += 1
        
        if np.any(self.pulls == 0):
            return np.argmin(self.pulls)
            
        empirical_mean = self.rewards / self.pulls
        confidence_bound = np.sqrt((2 * np.log(1 / self.delta)) / self.pulls)
        
        ucb_values = empirical_mean + confidence_bound
        return np.argmax(ucb_values)
        
    def update(self, arm, reward, context=None):
        self.pulls[arm] += 1
        self.rewards[arm] += reward


class LinUCB(Bandit):
    def __init__(self, n_arms, d, lambda_reg=1.0, delta=0.01, L=1.0, S=1.0,use_theoretical_beta=True, alpha=1.0):
        super().__init__(n_arms)
        self.d = d
        self.lambda_reg = lambda_reg
        self.alpha = alpha        
        self.delta = delta
        self.L = L
        self.S = S
        self.use_theoretical_beta = use_theoretical_beta
        self.t = 1
        self.beta_t = 1

        self.V = np.array([lambda_reg * np.eye(d) for _ in range(n_arms)])
        self.V_inv = np.array([np.linalg.inv(self.V[i]) for i in range(n_arms)])
        self.B = np.zeros((n_arms, d))

    def compute_theoretical_sqrt_beta(self):
        term1 = 2 * np.log(1.0 / self.delta)
        
        log_det_sum = 0
        for a in range(self.n_arms):
            det_a = np.linalg.det(self.V[a] + 1e-8 * np.eye(self.d))
            log_det_sum += np.log(det_a / (self.lambda_reg ** self.d))
            
        return np.sqrt(self.lambda_reg) * self.S + np.sqrt(term1 + log_det_sum)
    
    def select_arm(self, context):
        ucb_values = np.zeros(self.n_arms)

        if self.use_theoretical_beta:
            self.beta_t = self.compute_theoretical_sqrt_beta()
        else:
            self.beta_t = self.alpha

        ucb_values = np.zeros(self.n_arms)

        for a in range(self.n_arms):
            theta_hat = self.V_inv[a] @ self.B[a]
            variance = context.T @ self.V_inv[a] @ context
            ucb_values[a] = np.dot(context, theta_hat) + self.beta_t * np.sqrt(variance)

        for a in range(self.n_arms):
            theta_hat = self.V_inv[a] @ self.B[a]
            
            variance = context.T @ self.V_inv[a] @ context
            
            ucb_values[a] = np.dot(context, theta_hat) + self.alpha * np.sqrt(variance)
            
        return np.argmax(ucb_values)
        
    def update(self, arm, reward, context):
        self.t += 1
        self.V[arm] += np.outer(context, context)
        self.B[arm] += reward * context
        self.V_inv[arm] = np.linalg.inv(self.V[arm])

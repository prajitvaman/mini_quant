import numpy as np

class MonteCarloPricer:
    def __init__(self, S, K, T, r, sigma, N=10000, steps=252):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.N = N
        self.steps = steps
        self.dt = T / steps

    def simulate_paths(self, antithetic=True):
        """Simulates asset paths using Geometric Brownian Motion."""
        paths = np.zeros((self.N, self.steps + 1))
        paths[:, 0] = self.S
        
        # Implement Antithetic Variates for Variance Reduction
        if antithetic:
            Z = np.random.standard_normal((self.N // 2, self.steps))
            Z = np.vstack((Z, -Z))
        else:
            Z = np.random.standard_normal((self.N, self.steps))
            
        for t in range(1, self.steps + 1):
            paths[:, t] = paths[:, t-1] * np.exp((self.r - 0.5 * self.sigma**2) * self.dt + self.sigma * np.sqrt(self.dt) * Z[:, t-1])
        return paths

    def price_european_call(self):
        paths = self.simulate_paths()
        ST = paths[:, -1]
        payoffs = np.maximum(ST - self.K, 0)
        return np.exp(-self.r * self.T) * np.mean(payoffs)

    def price_asian_call(self):
        """Exotic Option: Asian Call (Average Price)."""
        paths = self.simulate_paths()
        average_prices = np.mean(paths, axis=1)
        payoffs = np.maximum(average_prices - self.K, 0)
        return np.exp(-self.r * self.T) * np.mean(payoffs)
        
    def price_up_and_out_call(self, barrier):
        """Exotic Option: Up-and-Out Barrier Call."""
        paths = self.simulate_paths()
        ST = paths[:, -1]
        # Check if the barrier was breached at any point
        barrier_breached = np.max(paths, axis=1) >= barrier
        payoffs = np.maximum(ST - self.K, 0)
        payoffs[barrier_breached] = 0  # Knocked out
        return np.exp(-self.r * self.T) * np.mean(payoffs)

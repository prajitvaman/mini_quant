import numpy as np
from scipy.stats import norm

class BlackScholes:
    def __init__(self, S, K, T, r, sigma):
        self.S = float(S)  # Current Stock Price
        self.K = float(K)  # Strike Price
        self.T = float(T)  # Time to Expiry
        self.r = float(r)  # Risk-Free Rate
        self.sigma = float(sigma)  # Volatility
        
        self.d1 = (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma**2) * self.T) / (self.sigma * np.sqrt(self.T))
        self.d2 = self.d1 - self.sigma * np.sqrt(self.T)

    def call_price(self):
        return self.S * norm.cdf(self.d1) - self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2)

    def put_price(self):
        return self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2) - self.S * norm.cdf(-self.d1)

    def greeks(self):
        delta_call = norm.cdf(self.d1)
        gamma = norm.pdf(self.d1) / (self.S * self.sigma * np.sqrt(self.T))
        vega = self.S * norm.pdf(self.d1) * np.sqrt(self.T)
        theta_call = -(self.S * norm.pdf(self.d1) * self.sigma) / (2 * np.sqrt(self.T)) - self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2)
        rho_call = self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(self.d2)
        
        return {"Delta": delta_call, "Gamma": gamma, "Vega": vega, "Theta": theta_call, "Rho": rho_call}

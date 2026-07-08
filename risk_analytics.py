import numpy as np

class RiskAnalytics:
    @staticmethod
    def calculate_var_cvar(portfolio_returns, confidence_level=0.95):
        """Calculates Historical Value-at-Risk and Conditional VaR."""
        if len(portfolio_returns) == 0:
            return 0.0, 0.0
            
        # Value at Risk
        var_threshold = np.percentile(portfolio_returns, (1 - confidence_level) * 100)
        
        # Conditional Value at Risk (Expected Shortfall)
        tail_losses = portfolio_returns[portfolio_returns <= var_threshold]
        cvar = tail_losses.mean() if len(tail_losses) > 0 else var_threshold
        
        return abs(var_threshold), abs(cvar)

    @staticmethod
    def sharpe_ratio(returns, risk_free_rate=0.0):
        """Calculates the annualized Sharpe Ratio."""
        excess_returns = returns - (risk_free_rate / 252)
        if excess_returns.std() == 0: return 0.0
        return np.sqrt(252) * (excess_returns.mean() / excess_returns.std())

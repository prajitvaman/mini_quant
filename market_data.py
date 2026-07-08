import yfinance as yf
import pandas as pd
import numpy as np

class MarketData:
    @staticmethod
    def get_stock_data(tickers, start_date, end_date):
        """Downloads historical stock data and handles missing values."""
        # CHANGED: 'Adj Close' to 'Close'
        data = yf.download(tickers, start=start_date, end=end_date)['Close'] 
        return data.dropna()
        
    @staticmethod
    def compute_log_returns(prices):
        """Calculates logarithmic returns."""
        return np.log(prices / prices.shift(1)).dropna()
        
    @staticmethod
    def annualized_volatility(log_returns, trading_days=252):
        """Calculates annualized volatility from daily log returns."""
        return log_returns.std() * np.sqrt(trading_days)

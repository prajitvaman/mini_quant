import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from market_data import MarketData
from black_scholes import BlackScholes
from monte_carlo import MonteCarloPricer
from risk_analytics import RiskAnalytics

st.set_page_config(page_title="Quant Framework", layout="wide")
st.title("Derivatives Pricing & Risk Analytics Framework")

# Sidebar Navigation
page = st.sidebar.selectbox("Select Module", ["Market Data", "Options Pricing (BSM & MC)", "Portfolio Risk"])

if page == "Market Data":
    st.header("Historical Market Data & Volatility")
    tickers = st.text_input("Enter Tickers (comma-separated)", "AAPL, MSFT, GOOG").split(",")
    tickers = [t.strip() for t in tickers]
    
    if st.button("Fetch Data"):
        data = MarketData.get_stock_data(tickers, "2020-01-01", "2024-01-01")
        st.line_chart(data)
        
        log_returns = MarketData.compute_log_returns(data)
        st.subheader("Annualized Volatility")
        vols = {ticker: MarketData.annualized_volatility(log_returns[ticker]) for ticker in tickers}
        st.write(pd.DataFrame(list(vols.items()), columns=["Ticker", "Volatility"]))

elif page == "Options Pricing (BSM & MC)":
    st.header("Option Pricing Engine")
    
    col1, col2, col3 = st.columns(3)
    S = col1.number_input("Spot Price", value=100.0)
    K = col2.number_input("Strike Price", value=100.0)
    T = col3.number_input("Time to Expiry (Years)", value=1.0)
    r = col1.number_input("Risk-Free Rate", value=0.05)
    sigma = col2.number_input("Volatility", value=0.20)
    
    st.subheader("Black-Scholes Analytics")
    bs = BlackScholes(S, K, T, r, sigma)
    st.write(f"**European Call Price:** ${bs.call_price():.4f}")
    st.write(f"**European Put Price:** ${bs.put_price():.4f}")
    st.json(bs.greeks())
    
    st.subheader("Monte Carlo Engine")
    sims = st.slider("Number of Simulations", 100, 50000, 10000)
    mc = MonteCarloPricer(S, K, T, r, sigma, N=sims)
    
    if st.button("Run Simulations"):
        st.write(f"**MC Vanilla Call Price:** ${mc.price_european_call():.4f}")
        st.write(f"**Asian Call Price:** ${mc.price_asian_call():.4f}")
        st.write(f"**Up-and-Out Call (Barrier=120):** ${mc.price_up_and_out_call(120):.4f}")

elif page == "Portfolio Risk":
    st.header("Value-at-Risk (VaR) & CVaR")
    
    # Generate dummy portfolio returns for demonstration
    np.random.seed(42)
    dummy_returns = np.random.normal(0.0005, 0.015, 1000)
    
    fig = px.histogram(dummy_returns, nbins=50, title="Portfolio Returns Distribution")
    st.plotly_chart(fig)
    
    var_95, cvar_95 = RiskAnalytics.calculate_var_cvar(dummy_returns, 0.95)
    var_99, cvar_99 = RiskAnalytics.calculate_var_cvar(dummy_returns, 0.99)
    sharpe = RiskAnalytics.sharpe_ratio(dummy_returns, risk_free_rate=0.0)
    
    metrics = {
        "Metric": ["VaR (95%)", "CVaR (95%)", "VaR (99%)", "CVaR (99%)", "Sharpe Ratio"],
        "Value": [f"{var_95:.2%}", f"{cvar_95:.2%}", f"{var_99:.2%}", f"{cvar_99:.2%}", f"{sharpe:.2f}"]
    }
    st.table(pd.DataFrame(metrics))

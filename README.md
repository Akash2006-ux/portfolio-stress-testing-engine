# Portfolio Stress Testing & Risk Attribution Engine

A Flask and Plotly web application for portfolio stress testing, historical tail-risk metrics, Euler volatility attribution, and what-if trim/hedge rebalancing previews.

## Features

* **Zero-State Initialization**: Starts clean with `$0.00` / empty state until tickers or a portfolio CSV are submitted.
* **Scenario & Custom Shock Overrides**: Supports built-in stress scenarios alongside per-ticker `TICKER:PCT` overrides (e.g., `AAPL:-20, QQQ:-8`).
* **Risk & Attribution Metrics**: Computes historical annualized volatility, 95% VaR and CVaR, maximum drawdown, Euler volatility contribution by holding, and per-asset stress dollar/loss shares.
* **What-If Trim / Hedge Preview**: Simulates reallocating a percentage of a holding into a target ticker (or cash) and compares baseline vs. adjusted stress loss.
* **Export**: Allows downloading stress results as a CSV.

## Project Structure

* `main.py` — Application entry point.
* `appRoutes.py` — Flask routes, input parsing, chart rendering, and preview API endpoint.
* `analysis.py` — Historical market data fetching, risk metrics, and Euler attribution calculations.
* `scenarios.py` — Stress scenario definitions and shock resolution.
* `templates/index.html` — Dashboard template and interactive chart/preview scripts.
* `tests.py` — Unit tests for parsing, weight normalization, and stress calculations.

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install flask yfinance pandas numpy plotly pytest

2. Current URL deployed through Render:
   https://portfolio-stress-testing-engine.onrender.com/

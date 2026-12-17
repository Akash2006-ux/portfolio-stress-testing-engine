# author: Akash Balakrishnan

import pandas as pd
import yfinance as yf


def load_portfolio(csv_path_or_buf="data/portfolio.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path_or_buf)
    df.columns = [c.strip() for c in df.columns]
    required = {"Ticker", "Shares", "Purchase price"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")

    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df = df[df["Ticker"] != ""].copy()
    df["Shares"] = pd.to_numeric(df["Shares"], errors="raise").astype(float)
    df["Purchase price"] = pd.to_numeric(df["Purchase price"], errors="raise").astype(float)
    if (df["Shares"] <= 0).any():
        raise ValueError("All holdings must have Shares greater than 0.")

    df["Cost Basis"] = df["Shares"] * df["Purchase price"]
    return df.reset_index(drop=True)


def _extract_close_series(raw: pd.DataFrame, ticker: str) -> pd.Series:
    if raw is None or raw.empty:
        return pd.Series(dtype="float64", name=ticker)

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))
        if ticker in lvl0 and "Close" in raw[ticker].columns:
            s = raw[ticker]["Close"]
        elif "Close" in lvl0 and ticker in lvl1:
            s = raw["Close"][ticker]
        else:
            return pd.Series(dtype="float64", name=ticker)
    else:
        if "Close" in raw.columns:
            s = raw["Close"]
        elif ticker in raw.columns:
            s = raw[ticker]
        else:
            return pd.Series(dtype="float64", name=ticker)

    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.name = ticker
    return s


def fetch_yfinance_prices(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    cleaned = []
    for t in tickers:
        sym = str(t).upper().strip()
        if sym and sym not in cleaned:
            cleaned.append(sym)

    if not cleaned:
        raise ValueError("No valid tickers provided.")

    raw = yf.download(
        tickers=cleaned,
        period=period,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    series_map = {}
    invalid_or_empty = []
    for sym in cleaned:
        s = _extract_close_series(raw, sym)
        if s.empty:
            invalid_or_empty.append(sym)
        else:
            series_map[sym] = s

    if invalid_or_empty:
        raise ValueError(
            f"Unable to fetch valid price history from yfinance for: {', '.join(invalid_or_empty)}"
        )

    prices = pd.DataFrame(series_map).sort_index()
    # Forward-fill only internal gaps across trading calendars, then drop leading NaNs
    prices = prices.ffill().dropna(how="any")
    if len(prices) < 2:
        raise ValueError("Not enough overlapping trading days to compute returns.")

    return prices[cleaned]


def compute_portfolio_returns(portfolio: pd.DataFrame, prices: pd.DataFrame) -> dict:
    tickers = portfolio["Ticker"].tolist()
    shares = portfolio.groupby("Ticker")["Shares"].sum().reindex(tickers)

    latest_prices = prices.iloc[-1][tickers].astype(float)
    position_values = latest_prices * shares
    total_value = float(position_values.sum())
    if total_value <= 0:
        raise ValueError("Total portfolio market value must be positive.")

    weights = position_values / total_value
    asset_returns = prices[tickers].pct_change().dropna(how="any")
    portfolio_returns = (asset_returns * weights).sum(axis=1)

    summary = portfolio.set_index("Ticker").loc[tickers].copy()
    summary["Latest Price"] = latest_prices.values
    summary["Market Value"] = position_values.values
    summary["Weight"] = weights.values
    summary["Weight (%)"] = weights.values * 100.0
    summary["Unrealized P&L"] = summary["Market Value"] - summary["Cost Basis"]

    return {
        "total_value": total_value,
        "weights": weights,
        "latest_prices": latest_prices,
        "position_values": position_values,
        "asset_returns": asset_returns,
        "portfolio_returns": portfolio_returns,
        "summary": summary,
    }
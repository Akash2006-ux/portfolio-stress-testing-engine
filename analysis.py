#author: Akash Balakrishnan

import pandas as pd
import yfinance as yf


def compute_correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    return asset_returns.corr()


def fetch_sectors_yfinance(tickers: list[str]) -> dict[str, str]:
    sector_map = {}
    for raw_t in tickers:
        sym = str(raw_t).upper().strip()
        sector = None
        try:
            tk = yf.Ticker(sym)
            info = tk.info or {}
            sector = info.get("sector") or info.get("quoteType")
        except Exception:
            sector = None

        if not sector or str(sector).strip() in {"", "None", "EQUITY"}:
            sector = "Unclassified / Multi-Asset"
        sector_map[sym] = str(sector).strip()
    return sector_map
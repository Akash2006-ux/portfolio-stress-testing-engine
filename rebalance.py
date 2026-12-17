# author: Akash Balakrishnan

import pandas as pd
from stress_testing import run_stress_scenario


def flag_concentration_risks(
    weights: pd.Series,
    vol_holdings: list[dict],
    stress_holdings: list[dict],
    weight_threshold_pct: float = 35.0,
    risk_contrib_threshold_pct: float = 40.0,
) -> list[dict]:
    """
    Identifies holdings with outsized weight, Euler volatility contribution,
    or stress loss share so a user or agent can see where risk is clustered.
    """
    vol_map = {r["ticker"]: r["risk_contribution_pct"] for r in vol_holdings}
    stress_map = {r["ticker"]: r["loss_share_pct"] for r in stress_holdings}

    flags = []
    for ticker, w in weights.items():
        w_pct = float(w) * 100.0
        rc_pct = float(vol_map.get(ticker, 0.0))
        loss_pct = float(stress_map.get(ticker, 0.0))

        reasons = []
        if w_pct >= weight_threshold_pct:
            reasons.append(f"High portfolio weight ({w_pct:.1f}%)")
        if rc_pct >= risk_contrib_threshold_pct:
            reasons.append(f"High volatility driver ({rc_pct:.1f}% of risk)")
        if loss_pct >= risk_contrib_threshold_pct:
            reasons.append(f"Large stress loss share ({loss_pct:.1f}% of shock)")

        if reasons:
            flags.append(
                {
                    "ticker": ticker,
                    "weight_pct": round(w_pct, 2),
                    "risk_contribution_pct": round(rc_pct, 2),
                    "loss_share_pct": round(loss_pct, 2),
                    "reasons": reasons,
                }
            )

    return sorted(flags, key=lambda x: x["risk_contribution_pct"], reverse=True)


def simulate_trim_or_hedge(
    weights: pd.Series,
    portfolio_value: float,
    sectors: dict[str, str],
    scenario: dict,
    trim_ticker: str | None = None,
    trim_pct: float = 0.0,
    hedge_ticker: str | None = None,
    hedge_sector: str = "Defensive / ETF",
    custom_ticker_shocks: dict[str, float] | None = None,
) -> dict:
    """
    Simulates trimming a concentrated holding by `trim_pct` (0–100) and
    reallocating that weight into `hedge_ticker` (or cash if none provided).
    Compares baseline vs. adjusted stress outcomes side by side.
    """
    baseline = run_stress_scenario(
        weights=weights,
        portfolio_value=portfolio_value,
        sectors=sectors,
        scenario=scenario,
        custom_ticker_shocks=custom_ticker_shocks,
    )

    adj_weights = weights.copy().astype(float)
    adj_sectors = dict(sectors)
    moved_weight = 0.0

    if trim_ticker:
        sym = trim_ticker.upper().strip()
        if sym in adj_weights.index and trim_pct > 0:
            frac = min(max(trim_pct / 100.0, 0.0), 1.0)
            moved_weight = float(adj_weights[sym]) * frac
            adj_weights[sym] = float(adj_weights[sym]) - moved_weight

    if moved_weight > 0 and hedge_ticker:
        h_sym = hedge_ticker.upper().strip()
        adj_weights[h_sym] = float(adj_weights.get(h_sym, 0.0)) + moved_weight
        adj_sectors.setdefault(h_sym, hedge_sector)

    # Drop zero-weight positions cleanly; remaining weight acts as cash (0% shock)
    adj_weights = adj_weights[adj_weights > 0]

    adjusted = run_stress_scenario(
        weights=adj_weights,
        portfolio_value=portfolio_value,
        sectors=adj_sectors,
        scenario=scenario,
        custom_ticker_shocks=custom_ticker_shocks,
    )

    loss_delta = adjusted["estimated_loss_dollars"] - baseline["estimated_loss_dollars"]

    return {
        "trim_ticker": trim_ticker.upper().strip() if trim_ticker else None,
        "trim_pct": trim_pct,
        "hedge_ticker": hedge_ticker.upper().strip() if hedge_ticker else "CASH",
        "reallocated_weight_pct": round(moved_weight * 100.0, 2),
        "baseline_loss_dollars": round(baseline["estimated_loss_dollars"], 2),
        "adjusted_loss_dollars": round(adjusted["estimated_loss_dollars"], 2),
        "loss_change_dollars": round(loss_delta, 2),
        "baseline_return_pct": round(baseline["stress_return_pct"], 2),
        "adjusted_return_pct": round(adjusted["stress_return_pct"], 2),
        "adjusted_holdings": adjusted["by_holding"],
    }
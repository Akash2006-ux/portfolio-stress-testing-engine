# author: Akash Balakrishnan

import pandas as pd


def resolve_asset_shock(
    ticker: str,
    sector: str,
    scenario: dict,
    custom_ticker_shocks: dict[str, float] | None = None,
) -> float:
    """
    Returns direct return shock S_i (as a decimal, e.g. -0.15 for -15%)
    for an individual stock or ETF without requiring an external benchmark.
    """
    sym = str(ticker).upper().strip()
    custom_map = {str(k).upper().strip(): float(v) for k, v in (custom_ticker_shocks or {}).items()}
    ticker_map = {str(k).upper().strip(): float(v) for k, v in scenario.get("ticker_shocks", {}).items()}
    sector_map = scenario.get("sector_shocks", {})
    default_shock = float(scenario.get("default_shock", -0.10))

    if sym in custom_map:
        return custom_map[sym]
    if sym in ticker_map:
        return ticker_map[sym]
    if sector in sector_map:
        return float(sector_map[sector])
    return default_shock


def run_stress_scenario(
    weights: pd.Series,
    portfolio_value: float,
    sectors: dict[str, str],
    scenario: dict,
    custom_ticker_shocks: dict[str, float] | None = None,
) -> dict:
    rows = []
    stress_portfolio_return = 0.0

    for ticker, w in weights.items():
        sym = str(ticker).upper().strip()
        w_f = float(w)
        sec = sectors.get(sym, "Unclassified / ETF")
        s_i = resolve_asset_shock(sym, sec, scenario, custom_ticker_shocks=custom_ticker_shocks)

        weighted_shock = w_f * s_i
        dollar_impact = float(portfolio_value) * weighted_shock
        stress_portfolio_return += weighted_shock

        rows.append(
            {
                "ticker": sym,
                "sector": sec,
                "weight": w_f,
                "weight_pct": w_f * 100.0,
                "asset_shock": s_i,
                "asset_shock_pct": s_i * 100.0,
                "weighted_shock_pct": weighted_shock * 100.0,
                "dollar_impact": dollar_impact,
            }
        )

    df_stress = pd.DataFrame(rows)
    total_dollar_impact = float(portfolio_value) * stress_portfolio_return
    estimated_loss_dollars = abs(min(total_dollar_impact, 0.0))

    total_abs_impact = float(df_stress["dollar_impact"].abs().sum()) if not df_stress.empty else 0.0
    if total_abs_impact > 0:
        df_stress["loss_share_pct"] = (df_stress["dollar_impact"].abs() / total_abs_impact) * 100.0
    else:
        df_stress["loss_share_pct"] = 0.0

    df_stress = df_stress.sort_values("dollar_impact", ascending=True)

    return {
        "scenario_label": scenario.get("label", "Custom Scenario"),
        "stress_return": stress_portfolio_return,
        "stress_return_pct": stress_portfolio_return * 100.0,
        "dollar_impact": total_dollar_impact,
        "estimated_loss_dollars": estimated_loss_dollars,
        "by_holding": df_stress.to_dict(orient="records"),
    }
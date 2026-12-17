# author: Akash Balakrishnan

import io
import json
import os
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.utils
from flask import Blueprint, Response, jsonify, render_template, request

from analysis import compute_correlation_matrix, fetch_sectors_yfinance
from rebalance import flag_concentration_risks, simulate_trim_or_hedge
from returns import compute_portfolio_returns, fetch_yfinance_prices, load_portfolio
from scenarios import SCENARIOS, get_scenario
from stress_testing import run_stress_scenario

bp = Blueprint("main", __name__)
DB_PATH = "stress_runs.sqlite"


def _init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                period TEXT,
                scenario_key TEXT,
                tickers TEXT,
                portfolio_value REAL,
                stress_loss_dollars REAL,
                vol_pct REAL
            )
            """
        )


def _log_run(period: str, scenario_key: str, tickers: list[str], value: float, loss: float, vol_pct: float):
    _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO runs (created_at, period, scenario_key, tickers, portfolio_value, stress_loss_dollars, vol_pct) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                period,
                scenario_key,
                ",".join(tickers),
                value,
                loss,
                vol_pct,
            ),
        )


def _annualized_vol_and_euler(weights: pd.Series, asset_returns: pd.DataFrame, trading_days: int = 252) -> dict:
    cols = list(asset_returns.columns)
    w = weights.reindex(cols).fillna(0.0).values
    cov_ann = (asset_returns.cov() * trading_days).values
    sigma_p = float(np.sqrt(max(float(w.T @ cov_ann @ w), 0.0)))
    marginal = cov_ann @ w

    holdings = []
    for i, t in enumerate(cols):
        rc_i = float((w[i] * marginal[i]) / sigma_p) if sigma_p > 0 else 0.0
        pct = (rc_i / sigma_p) * 100.0 if sigma_p > 0 else 0.0
        holdings.append(
            {
                "ticker": t,
                "weight_pct": round(float(w[i]) * 100.0, 2),
                "risk_contribution": round(rc_i, 4),
                "risk_contribution_pct": round(pct, 2),
            }
        )
    holdings.sort(key=lambda x: x["risk_contribution"], reverse=True)
    return {"vol_pct": round(sigma_p * 100.0, 2), "holdings": holdings}


def _var_cvar_mdd(port_returns: pd.Series, portfolio_value: float, confidence: float = 0.95) -> dict:
    alpha = (1.0 - confidence) * 100.0
    var_q = float(np.percentile(port_returns, alpha))
    tail = port_returns[port_returns <= var_q]
    cvar_q = float(tail.mean()) if not tail.empty else var_q

    wealth = (1.0 + port_returns).cumprod()
    mdd = float(((wealth - wealth.cummax()) / wealth.cummax()).min()) if not wealth.empty else 0.0

    var_loss = abs(min(var_q, 0.0))
    cvar_loss = abs(min(cvar_q, 0.0))
    return {
        "var_pct": round(var_loss * 100.0, 2),
        "var_dollar": round(portfolio_value * var_loss, 2),
        "cvar_pct": round(cvar_loss * 100.0, 2),
        "cvar_dollar": round(portfolio_value * cvar_loss, 2),
        "mdd_pct": round(mdd * 100.0, 2),
    }


def _parse_custom_tickers_df(tickers_raw: str, default_shares: float = 10.0) -> pd.DataFrame:
    symbols = [s.strip().upper() for s in tickers_raw.split(",") if s.strip()]
    unique_syms = list(dict.fromkeys(symbols))
    if not unique_syms:
        raise ValueError("Enter at least one valid ticker symbol.")
    return pd.DataFrame(
        {
            "Ticker": unique_syms,
            "Shares": [default_shares] * len(unique_syms),
            "Purchase price": [0.0] * len(unique_syms),
            "Cost Basis": [0.0] * len(unique_syms),
        }
    )


def _parse_custom_shocks(raw_text: str) -> dict[str, float]:
    """Parses strings like 'AAPL: -20, QQQ: -8' into {'AAPL': -0.20, 'QQQ': -0.08}."""
    out: dict[str, float] = {}
    if not raw_text or not raw_text.strip():
        return out

    for part in raw_text.split(","):
        token = part.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid shock '{token}'. Expected format 'TICKER:PCT' (e.g., AAPL:-20, QQQ:-8).")

        sym, raw_val = token.split(":", 1)
        sym_clean = sym.strip().upper()
        val_clean = raw_val.strip().replace("%", "")

        if not sym_clean:
            raise ValueError(f"Missing ticker in shock '{token}'. Expected 'TICKER:PCT'.")

        try:
            pct_val = float(val_clean)
        except ValueError as exc:
            raise ValueError(
                f"Invalid shock number in '{token}'. Expected 'TICKER:PCT' (e.g., AAPL:-20, QQQ:-8)."
            ) from exc

        out[sym_clean] = pct_val / 100.0

    return out


def _generate_explanations(sectors: dict[str, str], weights: pd.Series, vol_attr: dict, stress_res: dict) -> list[str]:
    notes = []
    sec_w = {}
    for t, w in weights.items():
        sec = sectors.get(t, "Unclassified / ETF")
        sec_w[sec] = sec_w.get(sec, 0.0) + float(w)

    top_sec, top_w = max(sec_w.items(), key=lambda x: x[1])
    notes.append(
        f"Largest exposure is {top_sec} ({top_w * 100:.1f}% weight). Under {stress_res['scenario_label']}, "
        f"estimated portfolio impact is ${stress_res['dollar_impact']:+,.2f} ({stress_res['stress_return_pct']:+.2f}%)."
    )
    if vol_attr["holdings"]:
        top_v = vol_attr["holdings"][0]
        notes.append(
            f"Euler risk attribution flags {top_v['ticker']} as the top volatility driver at "
            f"{top_v['risk_contribution_pct']:.1f}% of total annualized volatility ({vol_attr['vol_pct']:.2f}%)."
        )
    if stress_res["by_holding"]:
        worst = stress_res["by_holding"][0]
        notes.append(
            f"Biggest stress mover: {worst['ticker']} at ${worst['dollar_impact']:+,.2f} "
            f"({worst['loss_share_pct']:.1f}% of total absolute shock impact)."
        )
    return notes

def empty_analysis_state(period: str = "1y", scenario_key: str = "market_downturn") -> dict:
    return {
        "has_portfolio": False,
        "tickers": [],
        "tickers_param": "",
        "period": period,
        "scenario_key": scenario_key,
        "portfolio_value": 0.0,
        "annualized_volatility_pct": 0.0,
        "var_95_pct": 0.0,
        "var_95_dollar": 0.0,
        "cvar_95_pct": 0.0,
        "cvar_95_dollar": 0.0,
        "max_drawdown_pct": 0.0,
        "stress_loss_dollars": 0.0,
        "stress_return_pct": 0.0,
        "stress_holdings": [],
        "vol_holdings": [],
        "correlation": {},
        "sectors": {},
        "weights_map": {},
        "explanations": [],
        "risk_flags": [],
        "stress_chart_json": "",
        "vol_chart_json": "",
        "custom_shocks_map": {},
    }

def run_full_analysis(
    portfolio_df: pd.DataFrame,
    period: str = "1y",
    scenario_key: str = "market_downturn",
    custom_ticker_shocks: dict[str, float] | None = None,
) -> dict:
    tickers = portfolio_df["Ticker"].tolist()
    prices = fetch_yfinance_prices(tickers, period=period)
    ret_data = compute_portfolio_returns(portfolio_df, prices)

    total_val = ret_data["total_value"]
    weights = ret_data["weights"]
    asset_rets = ret_data["asset_returns"]
    port_rets = ret_data["portfolio_returns"]

    vol_attr = _annualized_vol_and_euler(weights, asset_rets)
    risk = _var_cvar_mdd(port_rets, total_val)
    corr_df = compute_correlation_matrix(asset_rets)
    sectors = fetch_sectors_yfinance(tickers)
    scenario = get_scenario(scenario_key)
    stress_res = run_stress_scenario(
        weights=weights,
        portfolio_value=total_val,
        sectors=sectors,
        scenario=scenario,
        custom_ticker_shocks=custom_ticker_shocks,
    )
    explanations = _generate_explanations(sectors, weights, vol_attr, stress_res)
    flags = flag_concentration_risks(weights, vol_attr["holdings"], stress_res["by_holding"])

    _log_run(period, scenario_key, tickers, total_val, stress_res["estimated_loss_dollars"], vol_attr["vol_pct"])

    # Plotly charts
    stress_fig = go.Figure(
        go.Bar(
            x=[r["ticker"] for r in stress_res["by_holding"]],
            y=[r["dollar_impact"] for r in stress_res["by_holding"]],
            marker_color=["#ef4444" if r["dollar_impact"] < 0 else "#22c55e" for r in stress_res["by_holding"]],
        )
    )
    stress_fig.update_layout(
        title=f"Stress Dollar Impact — {stress_res['scenario_label']}",
        yaxis_title="Dollar Impact ($)",
        xaxis_title="Ticker / ETF",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", color="#111827"),
        margin=dict(l=40, r=20, t=50, b=40),
        height=330,
    )

    vol_fig = go.Figure(
        go.Bar(
            x=[r["ticker"] for r in vol_attr["holdings"]],
            y=[r["risk_contribution_pct"] for r in vol_attr["holdings"]],
            marker_color="#38bdf8",
        )
    )
    vol_fig.update_layout(
        title="Euler Volatility Attribution (%)",
        yaxis_title="Risk Contribution (%)",
        xaxis_title="Ticker / ETF",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", color="#111827"),
        margin=dict(l=40, r=20, t=50, b=40),
        height=330,
    )

    return {
        "tickers": tickers,
        "tickers_param": ",".join(tickers),
        "period": period,
        "scenario_key": scenario_key,
        "portfolio_value": round(total_val, 2),
        "annualized_volatility_pct": vol_attr["vol_pct"],
        "var_95_pct": risk["var_pct"],
        "var_95_dollar": risk["var_dollar"],
        "cvar_95_pct": risk["cvar_pct"],
        "cvar_95_dollar": risk["cvar_dollar"],
        "max_drawdown_pct": risk["mdd_pct"],
        "stress_loss_dollars": round(stress_res["estimated_loss_dollars"], 2),
        "stress_return_pct": round(stress_res["stress_return_pct"], 2),
        "stress_holdings": stress_res["by_holding"],
        "vol_holdings": vol_attr["holdings"],
        "correlation": corr_df.round(3).to_dict(),
        "sectors": sectors,
        "weights_map": {k: round(float(v), 6) for k, v in weights.items()},
        "explanations": explanations,
        "risk_flags": flags,
        "stress_chart_json": json.dumps(stress_fig, cls=plotly.utils.PlotlyJSONEncoder),
        "vol_chart_json": json.dumps(vol_fig, cls=plotly.utils.PlotlyJSONEncoder),
        "custom_shocks_map": custom_ticker_shocks or {},
    }


@bp.route("/", methods=["GET", "POST"])
def index():
    period = request.form.get("period", "1y")
    scenario_key = request.form.get("scenario", "market_downturn")
    custom_tickers = request.form.get("custom_tickers", "").strip()
    custom_shocks_raw = request.form.get("custom_shocks", "").strip()
    error_msg = None

    try:
        portfolio_df = None
        if request.method == "POST" and custom_tickers:
            portfolio_df = _parse_custom_tickers_df(custom_tickers)
        elif (
            request.method == "POST"
            and "portfolio_file" in request.files
            and request.files["portfolio_file"].filename
        ):
            portfolio_df = load_portfolio(io.BytesIO(request.files["portfolio_file"].read()))

        if portfolio_df is None or portfolio_df.empty:
            result = empty_analysis_state(period=period, scenario_key=scenario_key)
        else:
            custom_shocks = _parse_custom_shocks(custom_shocks_raw)
            result = run_full_analysis(
                portfolio_df,
                period=period,
                scenario_key=scenario_key,
                custom_ticker_shocks=custom_shocks,
            )
            result["has_portfolio"] = True
    except Exception as exc:
        error_msg = str(exc)
        result = empty_analysis_state(period=period, scenario_key=scenario_key)

    return render_template(
        "index.html",
        result=result,
        error_msg=error_msg,
        scenarios=SCENARIOS,
        custom_tickers=custom_tickers,
        custom_shocks=custom_shocks_raw,
    )


@bp.route("/api/analyze", methods=["POST"])
def api_analyze():
    payload = request.get_json(force=True, silent=True) or {}
    period = payload.get("period", "1y")
    scenario_key = payload.get("scenario", "market_downturn")
    custom_shocks = payload.get("custom_ticker_shocks") or {}

    try:
        if payload.get("tickers"):
            portfolio_df = _parse_custom_tickers_df(",".join(payload["tickers"]))
        elif payload.get("holdings"):
            portfolio_df = pd.DataFrame(payload["holdings"])
            portfolio_df["Ticker"] = portfolio_df["Ticker"].astype(str).str.upper().str.strip()
            portfolio_df["Shares"] = portfolio_df["Shares"].astype(float)
            portfolio_df["Purchase price"] = portfolio_df["Purchase price"].astype(float)
            portfolio_df["Cost Basis"] = portfolio_df["Shares"] * portfolio_df["Purchase price"]
        else:
            portfolio_df = _parse_custom_tickers_df("AAPL,MSFT,NVDA,AMZN")

        data = run_full_analysis(portfolio_df, period=period, scenario_key=scenario_key, custom_ticker_shocks=custom_shocks)
        data.pop("stress_chart_json", None)
        data.pop("vol_chart_json", None)
        return jsonify(data)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@bp.route("/api/rebalance-preview", methods=["POST"])
def api_rebalance_preview():
    payload = request.get_json(force=True, silent=True) or {}
    try:
        weights = pd.Series({k.upper(): float(v) for k, v in payload["weights"].items()})
        portfolio_value = float(payload["portfolio_value"])
        sectors = payload.get("sectors", {})
        scenario = get_scenario(payload.get("scenario", "market_downturn"))
        preview = simulate_trim_or_hedge(
            weights=weights,
            portfolio_value=portfolio_value,
            sectors=sectors,
            scenario=scenario,
            trim_ticker=payload.get("trim_ticker"),
            trim_pct=float(payload.get("trim_pct", 0.0)),
            hedge_ticker=payload.get("hedge_ticker"),
            custom_ticker_shocks=payload.get("custom_ticker_shocks"),
        )
        return jsonify(preview)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@bp.route("/export/stress-report.csv")
def export_report():
    tickers_param = request.args.get("tickers", "AAPL,MSFT,NVDA,AMZN")
    period = request.args.get("period", "1y")
    scenario_key = request.args.get("scenario", "market_downturn")
    portfolio_df = _parse_custom_tickers_df(tickers_param)
    data = run_full_analysis(portfolio_df, period=period, scenario_key=scenario_key)
    buf = io.StringIO()
    pd.DataFrame(data["stress_holdings"]).to_csv(buf, index=False)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=stress_report_{scenario_key}.csv"},
    )
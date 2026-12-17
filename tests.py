# author: Akash Balakrishnan

import pandas as pd
import pytest

from appRoutes import _parse_custom_shocks
from rebalance import simulate_trim_or_hedge
from scenarios import get_scenario
from stress_testing import run_stress_scenario


def test_direct_stress_math():
    weights = pd.Series({"AAPL": 0.5, "GLD": 0.5})
    sectors = {"AAPL": "Technology", "GLD": "ETF"}
    res = run_stress_scenario(
        weights=weights,
        portfolio_value=10000.0,
        sectors=sectors,
        scenario=get_scenario("tech_downturn"),
        custom_ticker_shocks={"AAPL": -0.20, "GLD": 0.04},
    )
    # 0.5 * (-0.20) + 0.5 * (0.04) = -0.08 -> -$800
    assert abs(res["stress_return"] - (-0.08)) < 1e-9
    assert abs(res["estimated_loss_dollars"] - 800.0) < 1e-6


def test_trim_to_hedge_reduces_loss():
    weights = pd.Series({"QQQ": 1.0})
    sectors = {"QQQ": "ETF"}
    preview = simulate_trim_or_hedge(
        weights=weights,
        portfolio_value=10000.0,
        sectors=sectors,
        scenario=get_scenario("severe_tech_downturn"),
        trim_ticker="QQQ",
        trim_pct=50.0,
        hedge_ticker="GLD",
        custom_ticker_shocks={"QQQ": -0.25, "GLD": 0.02},
    )
    assert preview["adjusted_loss_dollars"] < preview["baseline_loss_dollars"]


def test_trim_to_cash_when_hedge_is_none():
    weights = pd.Series({"AAPL": 0.6, "QQQ": 0.4})
    sectors = {"AAPL": "Technology", "QQQ": "ETF"}
    preview = simulate_trim_or_hedge(
        weights=weights,
        portfolio_value=10000.0,
        sectors=sectors,
        scenario=get_scenario("market_downturn"),
        trim_ticker="AAPL",
        trim_pct=50.0,
        hedge_ticker=None,
        custom_ticker_shocks={"AAPL": -0.20, "QQQ": -0.10},
    )
    # Baseline: 0.6*(-0.20) + 0.4*(-0.10) = -0.16 -> $1,600
    # Trim 50% of AAPL (0.30 of portfolio) into cash (0.0 shock):
    # Adjusted: 0.30*(-0.20) + 0.40*(-0.10) + 0.30*(0.0) = -0.10 -> $1,000
    assert abs(preview["baseline_loss_dollars"] - 1600.0) < 1e-6
    assert abs(preview["adjusted_loss_dollars"] - 1000.0) < 1e-6


def test_equal_shock_trim_has_zero_change():
    weights = pd.Series({"AAPL": 0.5, "QQQ": 0.5})
    sectors = {"AAPL": "Technology", "QQQ": "ETF"}
    preview = simulate_trim_or_hedge(
        weights=weights,
        portfolio_value=10000.0,
        sectors=sectors,
        scenario=get_scenario("market_downturn"),
        trim_ticker="AAPL",
        trim_pct=25.0,
        hedge_ticker="QQQ",
        custom_ticker_shocks={"AAPL": -0.10, "QQQ": -0.10},
    )
    assert abs(preview["adjusted_loss_dollars"] - preview["baseline_loss_dollars"]) < 1e-6


def test_parse_custom_shocks_valid_and_whitespace():
    parsed = _parse_custom_shocks(" aapl : -20 , qqq: -8 , gld: +5% ")
    assert parsed == pytest.approx({"AAPL": -0.20, "QQQ": -0.08, "GLD": 0.05})


def test_parse_custom_shocks_empty_and_invalid():
    assert _parse_custom_shocks("") == {}
    assert _parse_custom_shocks("   ,  ") == {}
    for bad in ("AAPL", "AAPL:notanumber", ": -10"):
        with pytest.raises(ValueError):
            _parse_custom_shocks(bad)


if __name__ == "__main__":
    test_direct_stress_math()
    test_trim_to_hedge_reduces_loss()
    test_trim_to_cash_when_hedge_is_none()
    test_equal_shock_trim_has_zero_change()
    test_parse_custom_shocks_valid_and_whitespace()
    test_parse_custom_shocks_empty_and_invalid()
    print("All tests passed.")
# author: Akash Balakrishnan

SCENARIOS = {
    "market_downturn": {
        "label": "Market downturn (-10% baseline)",
        "description": "Direct -10% baseline shock applied across holdings unless overridden by ticker or sector.",
        "default_shock": -0.10,
        "sector_shocks": {},
        "ticker_shocks": {},
    },
    "tech_downturn": {
        "label": "Tech downturn (Tech -15%)",
        "description": "Direct -15% shock on Technology holdings and tech ETFs (e.g., QQQ, XLK); -4% default elsewhere.",
        "default_shock": -0.04,
        "sector_shocks": {"Technology": -0.15},
        "ticker_shocks": {"QQQ": -0.15, "XLK": -0.15, "SOXX": -0.15, "SMH": -0.15},
    },
    "severe_tech_downturn": {
        "label": "Severe tech downturn (Tech -25%)",
        "description": "Direct -25% shock on Technology holdings and tech ETFs; -8% default elsewhere.",
        "default_shock": -0.08,
        "sector_shocks": {"Technology": -0.25},
        "ticker_shocks": {"QQQ": -0.25, "XLK": -0.25, "SOXX": -0.25, "SMH": -0.25},
    },
    "interest_rate_shock": {
        "label": "Interest-rate shock (Rates +1 percentage point)",
        "description": "Direct shocks targeting rate-sensitive sectors, REITs/bonds/gold ETFs, and equities.",
        "default_shock": -0.05,
        "sector_shocks": {
            "Technology": -0.08,
            "Consumer Cyclical": -0.06,
            "Real Estate": -0.08,
            "Utilities": -0.05,
        },
        "ticker_shocks": {"TLT": -0.10, "VNQ": -0.08, "GLD": 0.03},
    },
}


def get_scenario(scenario_key: str) -> dict:
    return SCENARIOS.get(scenario_key, SCENARIOS["market_downturn"])
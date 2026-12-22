"""Auditable factor definitions; evidence is joined from completed result files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Names in this registry are implemented in build_research_panel. The proposed
# direction is a hypothesis, not an assertion of predictive value.
DEFINITIONS = [
    ("mom_4h", "momentum", "close[t]/close[t-4]-1", "close", 4),
    ("mom_24h", "momentum", "close[t]/close[t-24]-1", "close", 24),
    ("mom_168h", "momentum", "close[t]/close[t-168]-1", "close", 168),
    ("reversal_4h", "reversal", "-mom_4h", "close", 4),
    ("rv_24h", "risk", "std(hourly_return,24h)", "close", 24),
    ("volume_surprise_24h", "flow", "zscore(log(quote_volume),24h)", "quote_volume", 24),
    ("taker_pressure_24h", "flow", "EWM(2*taker_buy_quote_volume/quote_volume-1,24h)", "taker_buy_quote_volume,quote_volume", 24),
    ("vol_adjusted_mom_24h", "momentum", "mom_24h/(rv_24h*sqrt(24))", "close", 24),
    ("shock_reversal_4h", "reversal", "reversal_4h*max(volume_surprise_24h,0)", "close,quote_volume", 24),
    ("btc_residual_mom_24h", "reversal", "sum(asset_return-beta_168h*BTC_return,24h)", "close,BTC_close", 168),
    ("lower_wick_ratio", "rebound", "(min(open,close)-low)/(high-low)", "open,high,low,close", 1),
    ("close_location_value", "rebound", "(2*close-high-low)/(high-low)", "high,low,close", 1),
    ("failed_breakdown", "rebound", "low<prior_24h_low and close>prior_24h_low", "low,close", 25),
    ("selling_absorption", "rebound", "max(sell_share-0.5,0)*lower_wick_ratio*max(volume_surprise_24h,0)", "open,high,low,close,quote_volume,taker_buy_quote_volume", 24),
    ("volatility_compression", "risk", "-std(return,24h)/std(return,168h)", "close", 168),
    ("average_trade_size", "flow", "quote_volume/number_of_trades", "quote_volume,number_of_trades", 1),
]


def factor_catalog() -> pd.DataFrame:
    frame = pd.DataFrame(DEFINITIONS, columns=["factor", "family", "formula", "source_fields", "window_hours"])
    frame["source"] = "Binance USDⓈ-M hourly klines"
    frame["available_after"] = "hourly bar close; next-open execution assumption"
    frame["status"] = "candidate; no validated alpha claim"
    frame["evidence_file"] = ""
    # These research variants have different warm-up conventions; show their
    # provenance, but do not assign their IC to the production formula.
    related = frame.factor.isin(["failed_breakdown", "selling_absorption"])
    frame.loc[related, "status"] = "related historical screen failed; candidate only"
    frame.loc[related, "evidence_file"] = "docs/results/new_factor_families.csv (related variant)"
    return frame

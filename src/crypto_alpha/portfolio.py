from __future__ import annotations

import math

import numpy as np
import pandas as pd


def build_composite_weights(
    panel: pd.DataFrame,
    rebalance_hours: int = 4,
    liquid_assets: int = 15,
    tail_fraction: float = 0.2,
) -> pd.DataFrame:
    """Build equal-weight market-neutral positions from development-selected signals."""
    timestamps = panel.index.unique().sort_values()
    selected_times = timestamps[timestamps.hour % rebalance_hours == 0]
    records = []
    for timestamp in selected_times:
        cross_section = panel.loc[[timestamp]].dropna(
            subset=["reversal_4h", "rv_24h", "liquidity_24h"]
        ).copy()
        if len(cross_section) < 10:
            continue
        cross_section = cross_section.nlargest(min(liquid_assets, len(cross_section)), "liquidity_24h")
        reversal_rank = cross_section["reversal_4h"].rank(pct=True)
        low_vol_rank = (-cross_section["rv_24h"]).rank(pct=True)
        cross_section["score"] = (reversal_rank + low_vol_rank) / 2
        tail_count = max(1, int(math.floor(len(cross_section) * tail_fraction)))
        longs = cross_section.nlargest(tail_count, "score")
        shorts = cross_section.nsmallest(tail_count, "score")
        for symbol in longs["symbol"]:
            records.append({"timestamp": timestamp, "symbol": symbol, "weight": 1 / tail_count})
        for symbol in shorts["symbol"]:
            records.append({"timestamp": timestamp, "symbol": symbol, "weight": -1 / tail_count})
    return pd.DataFrame(records).set_index(["timestamp", "symbol"]).sort_index()


def run_backtest(
    panel: pd.DataFrame,
    weights: pd.DataFrame,
    holding_hours: int = 4,
    one_way_cost_bps: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = f"fwd_return_{holding_hours}h"
    returns = panel.reset_index().set_index(["timestamp", "symbol"])[target]
    positions = weights.join(returns.rename("asset_return"), how="left")
    if positions.loc[positions["weight"].ne(0), "asset_return"].isna().any():
        raise ValueError("Missing realized returns for held assets; truncate incomplete end periods explicitly")
    positions["contribution"] = positions["weight"] * positions["asset_return"]
    wide_weights = weights["weight"].unstack("symbol").fillna(0).sort_index()
    turnover = wide_weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = wide_weights.iloc[0].abs().sum()
    gross = positions["contribution"].groupby(level="timestamp").sum()
    cost = turnover * one_way_cost_bps / 10_000
    result = pd.DataFrame({"gross_return": gross, "turnover": turnover, "cost": cost})
    result["net_return"] = result["gross_return"] - result["cost"]
    result["gross_equity"] = (1 + result["gross_return"]).cumprod()
    result["net_equity"] = (1 + result["net_return"]).cumprod()
    return result, positions


def performance_metrics(returns: pd.Series, periods_per_year: int = 6 * 365) -> dict:
    clean = returns.dropna()
    equity = (1 + clean).cumprod()
    drawdown = equity / equity.cummax() - 1
    std = clean.std(ddof=1)
    return {
        "periods": int(len(clean)),
        "total_return": float(equity.iloc[-1] - 1),
        "annualized_return": float(equity.iloc[-1] ** (periods_per_year / len(clean)) - 1),
        "annualized_volatility": float(std * np.sqrt(periods_per_year)),
        "sharpe": float(clean.mean() / std * np.sqrt(periods_per_year)) if std > 0 else np.nan,
        "max_drawdown": float(drawdown.min()),
        "win_rate": float((clean > 0).mean()),
    }

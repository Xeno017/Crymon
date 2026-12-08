from __future__ import annotations

import numpy as np
import pandas as pd

FACTOR_COLUMNS = [
    "mom_4h",
    "mom_24h",
    "mom_168h",
    "reversal_4h",
    "rv_24h",
    "volume_surprise_24h",
    "taker_pressure_24h",
    "vol_adjusted_mom_24h",
    "shock_reversal_4h",
    "btc_residual_mom_24h",
]


def _rolling_beta(asset_returns: pd.Series, market_returns: pd.Series, window: int = 168) -> pd.Series:
    min_periods = max(24, window // 2)
    covariance = asset_returns.rolling(window, min_periods=min_periods).cov(market_returns)
    variance = market_returns.rolling(window, min_periods=min_periods).var()
    return covariance / variance.replace(0, np.nan)


def build_research_panel(panel: pd.DataFrame, horizons: tuple[int, ...] = (1, 4, 8, 24)) -> pd.DataFrame:
    """Build point-in-time factors and next-open forward-return targets.

    Every factor at timestamp t uses information available at or before close(t).
    Targets start at open(t+1), making the execution assumption explicit.
    """
    required = {"symbol", "open", "close", "quote_volume", "taker_buy_quote_volume"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = panel.copy().sort_index()
    grouped = out.groupby("symbol", group_keys=False)
    out["return_1h"] = grouped["close"].pct_change(fill_method=None)
    for hours in (4, 24, 168):
        out[f"mom_{hours}h"] = grouped["close"].pct_change(hours, fill_method=None)
    out["reversal_4h"] = -out["mom_4h"]
    out["rv_24h"] = grouped["return_1h"].transform(
        lambda s: s.rolling(24, min_periods=18).std()
    )

    log_quote_volume = np.log(out["quote_volume"].where(out["quote_volume"] > 0))
    volume_mean = log_quote_volume.groupby(out["symbol"]).transform(
        lambda s: s.rolling(24, min_periods=18).mean()
    )
    volume_std = log_quote_volume.groupby(out["symbol"]).transform(
        lambda s: s.rolling(24, min_periods=18).std()
    )
    out["volume_surprise_24h"] = (log_quote_volume - volume_mean) / volume_std.replace(0, np.nan)
    out["liquidity_24h"] = out["quote_volume"].groupby(out["symbol"]).transform(
        lambda s: s.rolling(24, min_periods=18).mean()
    )

    hourly_pressure = 2 * out["taker_buy_quote_volume"] / out["quote_volume"].replace(0, np.nan) - 1
    out["taker_pressure_24h"] = hourly_pressure.groupby(out["symbol"]).transform(
        lambda s: s.ewm(span=24, min_periods=12, adjust=False).mean()
    )
    out["vol_adjusted_mom_24h"] = out["mom_24h"] / (
        out["rv_24h"] * np.sqrt(24)
    ).replace(0, np.nan)
    out["shock_reversal_4h"] = out["reversal_4h"] * out["volume_surprise_24h"].clip(lower=0)

    returns_wide = out.pivot_table(index=out.index, columns="symbol", values="return_1h")
    if "BTCUSDT" in returns_wide:
        btc_returns = returns_wide["BTCUSDT"]
        residual_frames = []
        for symbol, symbol_frame in out.groupby("symbol"):
            asset_returns = symbol_frame["return_1h"]
            market = btc_returns.reindex(symbol_frame.index)
            beta = _rolling_beta(asset_returns, market)
            residual = asset_returns - beta * market
            residual_mom = residual.rolling(24, min_periods=18).sum()
            residual_frames.append(pd.Series(residual_mom.values, index=symbol_frame.index, name=symbol))
        residual_wide = pd.concat(residual_frames, axis=1)
        residual_long = residual_wide.stack(future_stack=True).rename("btc_residual_mom_24h")
        residual_long.index.names = ["timestamp", "symbol"]
        lookup = out.reset_index().set_index([out.index.name or "timestamp", "symbol"]).index
        out["btc_residual_mom_24h"] = residual_long.reindex(lookup).to_numpy()
    else:
        out["btc_residual_mom_24h"] = np.nan

    next_open = grouped["open"].shift(-1)
    for horizon in horizons:
        exit_open = grouped["open"].shift(-(horizon + 1))
        out[f"fwd_return_{horizon}h"] = exit_open / next_open - 1
    return out

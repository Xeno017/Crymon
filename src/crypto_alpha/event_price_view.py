"""Read-only minute chart for an existing event; no label or execution changes."""
from __future__ import annotations

import pandas as pd

from crypto_alpha.single_coin_shock import MINUTE, _Prepared


def event_price_window(data: _Prepared, event: dict) -> pd.DataFrame:
    start = pd.Timestamp(event["shock_started_at"])
    decision = pd.Timestamp(event["detected_at"])
    exit_ = pd.Timestamp(event["scheduled_exit_at"])
    if not start < decision <= data.as_of or exit_ != start + 36*MINUTE:
        raise ValueError("Chart requires a formed 30-minute workbench event")
    grid = pd.date_range(start - 120*MINUTE, exit_, freq="min")
    indexed = data.candle.reindex(grid)
    present = grid.isin(data.candle.index)
    known = indexed["close"].notna()
    state = pd.Series("未收到或缺失", index=grid)
    state.loc[grid + MINUTE > data.as_of] = "尚未结束"
    state.loc[present & ~known] = "不可用"
    state.loc[known] = "已收可用"
    return pd.DataFrame({
        "分钟结束 UTC": [t.isoformat() for t in grid + MINUTE],
        "距冲击开始分钟": (grid + MINUTE - start) // MINUTE,
        "收盘价": indexed["close"].to_numpy(),
        "状态": state.to_numpy(),
        "连续区段": (~known).cumsum().to_numpy(),
    })


def blind_shape_window(data: _Prepared, event: dict) -> pd.DataFrame:
    """Only pre-range and shock close series as known by that case's decision."""
    start = pd.Timestamp(event["shock_started_at"])
    decision = pd.Timestamp(event["detected_at"])
    end = start + 5 * MINUTE
    if not end <= decision < end + MINUTE or decision > data.as_of:
        raise ValueError("Blind review requires a formed shock with a valid decision clock")
    idx = pd.date_range(start - 120 * MINUTE, periods=125, freq="min")
    visible = data.candle.reindex(idx)
    # Prepared data is as of the global replay cutoff; restrict again to case-time receipt.
    on_time = visible["receipt_ms"].le(decision.value // 1_000_000)
    close = visible["close"].where(on_time)
    ref = close.iloc[119]  # final pre-shock minute
    if pd.isna(ref) or ref <= 0:
        raise ValueError("Price reference is unavailable at the decision")
    return pd.DataFrame({
        "距冲击开始分钟": (idx + MINUTE - start) // MINUTE,
        "相对冲击前收盘 bp": (close.to_numpy() / ref - 1) * 10_000,
        "连续区段": close.isna().cumsum().to_numpy(),
    })

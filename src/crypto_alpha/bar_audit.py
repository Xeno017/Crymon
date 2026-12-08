"""Content checks that distinguish archive rows from observed trading activity."""
from __future__ import annotations

import numpy as np
import pandas as pd


def audit_kline_frame(frame, month):
    columns = ["open_time", "open", "high", "low", "close", "volume", "quote_volume"]
    if not set(columns).issubset(frame.columns):
        raise ValueError("Missing historical kline columns")
    frame = frame[columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite historical kline values")
    times = pd.DatetimeIndex(pd.to_datetime(frame.open_time, unit="ms", utc=True))
    if times.duplicated().any():
        raise ValueError("Duplicate historical hourly bars")
    if (times != times.floor("h")).any() or any(times.strftime("%Y-%m") != month):
        raise ValueError("Historical bars outside expected month or hourly grid")
    if not times.is_monotonic_increasing:
        raise ValueError("Unsorted historical hourly bars")
    prices = frame[["open", "high", "low", "close"]]
    if ((prices <= 0).any().any() or (frame[["volume", "quote_volume"]] < 0).any().any() or
            (frame.high < prices.max(axis=1)).any() or (frame.low > prices.min(axis=1)).any()):
        raise ValueError("Invalid historical OHLC or volume")
    positive = frame.quote_volume.to_numpy() > 0
    def stamp(index):
        return index.isoformat() if pd.notna(index) else None
    return {"rows": len(frame), "first_bar": stamp(times.min()), "last_bar": stamp(times.max()),
        "positive_quote_rows": int(positive.sum()), "zero_quote_rows": int((~positive).sum()),
        "first_positive_quote_bar": stamp(times[positive].min()),
        "last_positive_quote_bar": stamp(times[positive].max()),
        "close_price_changes": int(frame.close.diff().dropna().ne(0).sum()),
        "internal_gaps_over1h": int((times.to_series().diff() > pd.Timedelta(hours=1)).sum()),
        "base_quote_zero_disagreement": int(((frame.volume.to_numpy() > 0) != positive).sum()),
        "quote_volume_sum": float(frame.quote_volume.sum())}

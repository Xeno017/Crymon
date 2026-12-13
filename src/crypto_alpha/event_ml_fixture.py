"""Deterministic synthetic minute bars for offline Workbench UI/testing."""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_minutes() -> pd.DataFrame:
    frames = []
    base = pd.Timestamp("2025-03-01T00:00:00Z")
    for day in range(84):
        t = pd.date_range(base + pd.Timedelta(days=day), periods=175, freq="min")
        minute = pd.DataFrame({"symbol": "FIXTUREUSDT", "timestamp": t,
                               "available_at": t + pd.Timedelta(minutes=1), "usable": True,
                               "open": 100., "high": 100.1, "low": 99.9, "close": 100.,
                               "volume": 1., "quote_volume": 100., "trade_count": 1})
        if day % 4 == 0:
            minute.loc[20, "high"] = 102.
        px = 99 - 0.02 * (day % 3)
        minute.loc[124, ["low", "close"]] = px
        minute.loc[125:, ["open", "high", "low", "close"]] = px
        if day % 9 == 0:
            minute.loc[143, "usable"] = False
        elif (day % 5 + day % 3) % 2:
            move = np.linspace(0, 0.42, num=len(minute.loc[126:156]))
            minute.loc[126:156, ["open", "high", "low", "close"]] = (px + move)[:, None] * np.ones((1, 4))
        frames.append(minute)
    return pd.concat(frames, ignore_index=True)

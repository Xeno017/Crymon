"""Research-family contracts; registration is not an alpha endorsement."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Family:
    name: str
    horizon_hours: tuple[int, int]
    mechanism: str
    required_features: tuple[str, ...]
    status: str = "candidate"


FAMILIES = {
    "momentum": Family("momentum", (24, 672), "trend persistence",
                       ("mom_24h", "btc_residual_mom_24h")),
    "rebound": Family("rebound", (1, 72), "adverse shock recovery",
                      ("shock_reversal_4h", "volume_surprise_24h")),
    "order_flow": Family("order_flow", (1, 24), "aggressor imbalance",
                         ("taker_pressure_24h",)),
    "carry": Family("carry", (8, 720), "perpetual financing differential",
                    ("settled_funding_7d",)),
    "extreme_altcoin": Family("extreme_altcoin", (1, 4320),
                              "early liquidity expansion with tail risk",
                              ("verified_onchain_liquidity", "holder_concentration")),
}


def family_availability(frame: pd.DataFrame) -> pd.DataFrame:
    """Describe feature coverage; no zero-filling of unavailable sources."""
    rows = []
    for family in FAMILIES.values():
        missing = [c for c in family.required_features if c not in frame]
        valid = (frame[list(family.required_features)].notna().all(axis=1)
                 if not missing else pd.Series(False, index=frame.index))
        rows.append({"family": family.name, "status": family.status,
                     "missing_features": ",".join(missing),
                     "available_rows": int(valid.sum()),
                     "total_rows": len(frame)})
    return pd.DataFrame(rows)


def family_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Transparent exploratory scores, ranked within each timestamp."""
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("A timezone-aware decision-time index is required")
    if "symbol" not in frame:
        raise ValueError("symbol is required")
    if frame.reset_index().duplicated([frame.index.name or "index", "symbol"]).any():
        raise ValueError("Duplicate timestamp/symbol observations")
    pieces = []
    for name, family in FAMILIES.items():
        if any(c not in frame for c in family.required_features):
            continue
        values = frame[list(family.required_features)].astype(float)
        if name == "rebound":
            values = values.assign(volume_surprise_24h=values.volume_surprise_24h.clip(lower=0))
        ranks = values.groupby(frame.index).rank(pct=True)
        score = ranks.mean(axis=1).where(values.notna().all(axis=1))
        pieces.append(pd.DataFrame({"timestamp": frame.index, "symbol": frame.symbol.to_numpy(),
                                    "family": name, "score": score.to_numpy()}))
    if not pieces:
        return pd.DataFrame(columns=["timestamp", "symbol", "family", "score"])
    result = pd.concat(pieces, ignore_index=True)
    result["score"] = result.score.replace([np.inf, -np.inf], np.nan)
    return result

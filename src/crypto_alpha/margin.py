"""Conservative cross-margin breach screen for linear perpetual positions.

This screen is not an exchange liquidation simulator: simultaneous intrabar
extremes need not have occurred, and no forced fill is invented.
"""
from __future__ import annotations

import numpy as np


def adverse_margin_state(units, reference_prices, lows, highs, equity,
                         maintenance_rate, close_fee_bps=0.0):
    """Stress existing holdings at adverse bar extremes, before any new fill."""
    q, ref, lo, hi = [np.asarray(x, dtype=float) for x in
                      (units, reference_prices, lows, highs)]
    if not (q.shape == ref.shape == lo.shape == hi.shape) or q.ndim != 1:
        raise ValueError("Position and price axes must match")
    if (not np.isfinite(np.r_[q, ref, lo, hi, equity, maintenance_rate, close_fee_bps]).all()
            or (ref <= 0).any() or (lo <= 0).any() or (hi < lo).any()
            or equity <= 0 or not 0 <= maintenance_rate < 1 or close_fee_bps < 0):
        raise ValueError("Invalid margin input")
    adverse = np.where(q >= 0, lo, hi)
    stressed_equity = float(equity + q @ (adverse - ref))
    stressed_notional = float(np.abs(q) @ adverse)
    required = stressed_notional * (maintenance_rate + close_fee_bps / 10_000)
    return {"stressed_equity": stressed_equity,
            "stressed_notional": stressed_notional,
            "maintenance_plus_close_fee": required,
            "breach": bool(stressed_equity <= required)}

"""Create a fresh offline dashboard fixture for the Node interaction check."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from crypto_alpha.long_rebound import long_rebound_study
from crypto_alpha.shock_dashboard import render_dashboard, render_long_dashboard
from crypto_alpha.shock_ledger import outcome_ledger


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--long-only", action="store_true")
    args = p.parse_args()
    path = args.output
    t = pd.date_range("2025-05-01T00:00:00Z", periods=190, freq="min")
    minute = pd.DataFrame({
        "symbol": "FIXTUREUSDT", "timestamp": t, "available_at": t + pd.Timedelta(minutes=1),
        "usable": True, "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0,
        "volume": 1.0, "quote_volume": 100.0, "trade_count": 1,
    })
    minute.loc[124, ["low", "close"]] = 99.0
    minute.loc[125:, ["open", "high", "low", "close"]] = 99.0
    minute.loc[188:, "usable"] = False
    if args.long_only:
        missing, pending = minute.copy(), minute.copy()
        missing.loc[126, "usable"] = False
        missing.loc[20, "high"] = 103.
        for c in ("timestamp", "available_at"):
            missing[c] += pd.Timedelta(days=1)
            pending[c] += pd.Timedelta(days=2)
        report = long_rebound_study(pd.concat([minute, missing, pending]), pending.available_at.iloc[124])
        states = [row["status"] for row in report["events"]]
        if states != ["observed_price_proxy", "entry_proxy_unavailable", "awaiting_entry_clock"]:
            raise RuntimeError(f"Unexpected long-only fixture states: {states}")
        report["input_sha256"] = "0" * 64
        with path.open("x", encoding="utf-8") as f:
            f.write(render_long_dashboard(report, "modeled"))
        return
    report = outcome_ledger(minute, minute.available_at.iloc[-1])
    if len(report["events"]) != 1:
        raise RuntimeError("Synthetic fixture should have one completed event")
    report["input_sha256"] = "0" * 64  # Synthetic fixture, no data file.
    report["minute_audit"] = {
        "audit_sha256": "1" * 64,  # Fixture values to exercise audit panel rendering.
        "visible_minutes": 190, "usable_minutes": 188,
        "quality_counts": {"cross_source_conflict": 1, "missing_minute": 1},
    }
    with path.open("x", encoding="utf-8") as f:
        f.write(render_dashboard(report, "modeled"))


if __name__ == "__main__":
    main()

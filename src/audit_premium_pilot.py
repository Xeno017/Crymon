"""Check 50-asset premium-index archive coverage before factor construction."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd

from research_derivatives import ROOT


def main() -> None:
    manifest = pd.read_csv(ROOT / "outputs/premium_index_pilot.csv")
    if len(manifest) != 50 or not manifest.status.eq("verified").all():
        raise ValueError("Pilot manifest is not 50 verified archives")
    expected = pd.date_range("2024-01-01", "2024-01-31 23:00", freq="h", tz="UTC")
    rows = []
    for symbol in sorted(manifest.symbol):
        path = ROOT / f"data/derivatives/premiumIndexKlines/{symbol}-1h-2024-01.zip"
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"ZIP CRC failed: {symbol}")
            frame = pd.read_csv(archive.open(archive.namelist()[0]))
        timestamp = pd.to_datetime(frame.open_time, unit="ms", utc=True)
        close = pd.to_numeric(frame.close, errors="coerce")
        if not timestamp.is_unique or not pd.DatetimeIndex(timestamp).equals(expected):
            raise ValueError(f"Missing, duplicated or misordered hours: {symbol}")
        if not np.isfinite(close).all():
            raise ValueError(f"Nonfinite premium: {symbol}")
        rows.append({"symbol": symbol, "hours": len(frame), "median_premium": close.median(),
                     "min_premium": close.min(), "max_premium": close.max(),
                     "quote_volume_all_zero": bool(frame.quote_volume.eq(0).all())})
    out = ROOT / "outputs"
    pd.DataFrame(rows).to_csv(out / "premium_index_pilot_coverage.csv", index=False)
    (out / "premium_index_pilot_protocol.json").write_text(json.dumps({
        "status": "completed", "source": "official Binance USD-M monthly premiumIndexKlines 1h",
        "period": "2024-01", "assets": 50, "expected_hours_per_asset": len(expected),
        "source_checks": "official SHA-256 manifest, ZIP CRC, unique exact hourly grid, finite close",
        "field_warning": "premium-index kline quote_volume is zero; use futures trade klines for liquidity",
        "inference_limit": "coverage and numerical plausibility only; no predictive or trading result",
    }, indent=2), encoding="utf-8")
    print(f"verified {len(rows)} assets x {len(expected)} hours", flush=True)


if __name__ == "__main__":
    main()

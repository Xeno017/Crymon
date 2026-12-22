"""Descriptive 2024 extreme-run-up inventory from verified futures archives.

Run-up is a hindsight label for case selection, never a signal or backtest.
"""
from __future__ import annotations

import hashlib
import json
import zipfile

import pandas as pd

from research_derivatives import ROOT


def summarize_daily(daily, min_quote=100_000):
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D", tz="UTC")
    daily = daily.reindex(days)
    active = daily.quote_volume.ge(min_quote) & daily.close.gt(0)
    sustained = active.rolling(7, min_periods=7).sum().eq(7)
    valid = daily.close.where(sustained)
    if valid.notna().sum() < 7:
        return None
    ratio = valid / valid.cummin()
    peak = ratio.idxmax()
    trough = valid.loc[:peak].idxmin()
    first = valid.first_valid_index()
    return {"active_days": int(active.sum()), "sustained_days": int(sustained.sum()),
            "first_sustained_day": first.isoformat(),
            "max_trough_to_peak_multiple": float(ratio.loc[peak]),
            "trough_day": trough.isoformat(), "peak_day": peak.isoformat(),
            "trough_close": float(valid.loc[trough]), "peak_close": float(valid.loc[peak]),
            "first_to_peak_multiple": float(valid.loc[peak] / valid.loc[first]),
            "quote_volume_on_trough_day": float(daily.loc[trough, "quote_volume"]),
            "quote_volume_on_peak_day": float(daily.loc[peak, "quote_volume"])}


def main():
    out = ROOT / "outputs"
    protocol = json.loads((out / "historical_prices_content_protocol.json").read_text())
    if protocol["status"] != "completed":
        raise ValueError("Historical archive audit is incomplete")
    manifest = pd.read_csv(out / "historical_prices_content.csv")
    manifest = manifest.loc[manifest.month.str.startswith("2024-")]
    if not manifest.status.eq("parsed").all():
        raise ValueError("Unparsed 2024 archive")
    rows = []
    for symbol, group in manifest.groupby("symbol"):
        chunks = []
        for record in group.itertuples(index=False):
            path = ROOT / "data/historical_universe/klines" / f"{symbol}-1h-{record.month}.zip"
            if hashlib.sha256(path.read_bytes()).hexdigest() != record.sha256:
                raise ValueError(f"Changed archive: {path.name}")
            with zipfile.ZipFile(path) as archive:
                names = [name for name in archive.namelist() if name.endswith(".csv")]
                if len(names) != 1:
                    raise ValueError(f"Invalid archive: {path.name}")
                frame = pd.read_csv(archive.open(names[0]),
                                    usecols=["open_time", "close", "quote_volume"])
            frame["time"] = pd.to_datetime(frame.open_time, unit="ms", utc=True)
            chunks.append(frame.set_index("time")[["close", "quote_volume"]])
        hourly = pd.concat(chunks).sort_index()
        if hourly.index.has_duplicates:
            raise ValueError(f"Duplicate bars: {symbol}")
        daily = hourly.resample("D").agg({"close": "last", "quote_volume": "sum"})
        result = summarize_daily(daily)
        if result:
            rows.append({"symbol": symbol, **result})
    table = pd.DataFrame(rows).sort_values("max_trough_to_peak_multiple", ascending=False)
    table.to_csv(ROOT / "docs/results/altcoin_2024_runup_screen.csv", index=False)
    summary = {"status": "completed", "period": "2024", "archive_files_rehashed": len(manifest),
        "symbols_screened": int(manifest.symbol.nunique()), "symbols_with_seven_active_days": len(table),
        "daily_quote_threshold_usdt": 100_000,
        "over_100x": int(table.max_trough_to_peak_multiple.ge(100).sum()),
        "over_10x": int(table.max_trough_to_peak_multiple.ge(10).sum()),
        "definition": "maximum later daily close / earlier daily close, both after seven consecutive days with at least $100k futures quote volume; hindsight descriptive label",
        "limitations": "futures listing can postdate launch and miss early 100x moves; contract names are not unique underlying assets; no manipulation inference, funding, costs or delisting exit"}
    (ROOT / "docs/results/altcoin_2024_runup_protocol.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(table.head(25).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

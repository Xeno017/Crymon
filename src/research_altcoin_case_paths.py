"""Descriptive 2024–2026 paths for disclosed altcoin case sample."""
from __future__ import annotations

import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

from research_derivatives import ROOT


def read_verified(path, digest, period):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed source: {path.name}")
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Invalid ZIP: {path.name}")
        frame = pd.read_csv(archive.open(names[0]),
                            usecols=["open_time", "open", "high", "low", "close", "quote_volume"])
    frame.index = pd.to_datetime(frame.open_time, unit="ms", utc=True)
    if (frame.index.has_duplicates or not frame.index.is_monotonic_increasing or
            not np.all(frame.index.strftime("%Y-%m") == period)):
        raise ValueError(f"Invalid timestamps: {path.name}")
    return frame.drop(columns="open_time")


def path_features(daily):
    daily = daily.reindex(pd.date_range("2024-01-01", "2026-11-30", freq="D", tz="UTC"))
    active = daily.quote_volume.ge(100_000) & daily.close.gt(0)
    sustained = active.rolling(7, min_periods=7).sum().eq(7)
    price = daily.close.where(sustained)
    if price.notna().sum() < 7:
        return None
    multiple = price / price.cummin()
    peak = multiple.idxmax()
    trough = price.loc[:peak].idxmin()
    after = price.loc[peak + pd.Timedelta(days=1):peak + pd.Timedelta(days=30)].dropna()
    return {"active_days": int(active.sum()), "first_sustained_day": price.first_valid_index().isoformat(),
        "max_trough_to_peak_multiple": float(multiple.loc[peak]),
        "trough_day": trough.isoformat(), "peak_day": peak.isoformat(),
        "trough_close": float(price.loc[trough]), "peak_close": float(price.loc[peak]),
        "peak_day_quote_usdt": float(daily.loc[peak, "quote_volume"]),
        "next30d_min_vs_peak": float(after.min() / price.loc[peak] - 1) if len(after) else np.nan,
        "max_30d_close_multiple": float((price / price.shift(30)).max()),
        "max_1d_close_multiple": float((price / price.shift(1)).max())}


def main():
    config = json.loads((ROOT / "config/altcoin_case_study.json").read_text())
    old = pd.read_csv(ROOT / "outputs/historical_prices_content.csv")
    new = pd.read_csv(ROOT / "outputs/altcoin_daily_downloads.csv")
    if new.duplicated(["symbol", "month"]).any() or not new.status.eq("verified").all():
        raise ValueError("Incomplete new daily source")
    rows = []
    for symbol in config["symbols"]:
        frames = []
        for row in old.loc[(old.symbol == symbol) & old.month.str.startswith("2024-")].itertuples(index=False):
            if row.status != "parsed":
                raise ValueError("Unparsed 2024 source")
            path = ROOT / "data/historical_universe/klines" / f"{symbol}-1h-{row.month}.zip"
            frames.append(read_verified(path, row.sha256, row.month))
        hourly = pd.concat(frames).sort_index() if frames else pd.DataFrame()
        if not hourly.empty:
            prior = hourly.resample("D").agg({"open": "first", "high": "max", "low": "min",
                                              "close": "last", "quote_volume": "sum"})
        else:
            prior = pd.DataFrame(columns=["open", "high", "low", "close", "quote_volume"])
        newer = []
        for row in new.loc[new.symbol == symbol].itertuples(index=False):
            path = ROOT / "data/altcoin_daily" / f"{symbol}-1d-{row.month}.zip"
            newer.append(read_verified(path, row.sha256, row.month))
        daily = pd.concat([prior, *newer]).sort_index()
        if daily.index.has_duplicates:
            raise ValueError(f"Duplicate daily bars: {symbol}")
        features = path_features(daily)
        if features:
            rows.append({"symbol": symbol, **features})
    table = pd.DataFrame(rows).sort_values("max_trough_to_peak_multiple", ascending=False)
    table.to_csv(ROOT / "docs/results/altcoin_2024_2026_case_paths.csv", index=False)
    protocol = {"status": "completed", "period": "2024-01 to 2026-11",
        "sample": "26 retrospective cases in config/altcoin_case_study.json",
        "new_1d_archives_verified": len(new),
        "over_100x": int(table.max_trough_to_peak_multiple.ge(100).sum()),
        "over_10x": int(table.max_trough_to_peak_multiple.ge(10).sum()),
        "definition": "maximum forward trough-to-peak daily close multiple after seven consecutive days with >=$100k futures quote volume",
        "limitations": "hindsight case selection; no pre-futures-launch return, DEX data, manipulation label, funding-adjusted return or execution model"}
    (ROOT / "docs/results/altcoin_2024_2026_case_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Audit one historical decision from verified archives without inventing status."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from crypto_alpha.universe import daily_universe

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision", default="2024-06-01T01:00:00Z")
    args = parser.parse_args()
    decision = pd.Timestamp(args.decision)
    if decision.tzinfo is None:
        raise ValueError("Decision must have a timezone")
    decision = decision.tz_convert("UTC")
    grid = pd.date_range(end=decision - pd.Timedelta(hours=1), periods=168, freq="h")
    months = set(grid.strftime("%Y-%m"))
    out = ROOT / "outputs"
    source = pd.read_csv(out / "historical_prices_content.csv")
    inventory = pd.read_csv(out / "historical_universe_inventory.csv")
    protocol = json.loads((out / "historical_prices_content_protocol.json").read_text())
    if protocol["status"] != "completed" or not source.status.eq("parsed").all():
        raise ValueError("Historical archive content audit is incomplete")
    if not months.issubset(set(source.month)):
        raise ValueError("Decision window extends beyond audited archives")
    selected = source.loc[source.month.isin(months)]
    frames = []
    for row in selected.itertuples(index=False):
        path = ROOT / "data/historical_universe/klines" / f"{row.symbol}-1h-{row.month}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Historical archive changed: {path.name}")
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"Invalid archive CSV count: {path.name}")
            frame = pd.read_csv(archive.open(names[0]),
                                usecols=["open_time", "close", "quote_volume"])
        frame["timestamp"] = pd.to_datetime(frame.open_time, unit="ms", utc=True)
        frame = frame.loc[frame.timestamp.isin(grid), ["timestamp", "close", "quote_volume"]]
        if not frame.empty:
            frames.append(frame.assign(symbol=row.symbol))
    bars = pd.concat(frames, ignore_index=True)
    symbols = inventory.loc[inventory.study_archive_months.gt(0), "symbol"]
    result = daily_universe(bars, decision, symbols)
    result["in_fixed50"] = result.symbol.isin(
        inventory.loc[inventory.in_fixed50, "symbol"])
    stamp = decision.strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / "docs/results" / f"pit_universe_{stamp}.csv"
    result.to_csv(path, index=False)
    summary = {"decision_utc": decision.isoformat(), "archived_instrument_names": len(result),
        "data_candidates": int(result.data_candidate.sum()),
        "data_candidates_outside_fixed50": int((result.data_candidate & ~result.in_fixed50).sum()),
        "tradable_eligible": int(result.eligible.sum()), "status_evidence": "none",
        "source_archives_rehashed": len(selected),
        "content_manifest_sha256": hashlib.sha256(
            (out / "historical_prices_content.csv").read_bytes()).hexdigest(),
        "inventory_sha256": hashlib.sha256(
            (out / "historical_universe_inventory.csv").read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(
            (ROOT / "config/research.json").read_bytes()).hexdigest(),
        "limitation": "Retrospective archive activity only; no historical exchange status or executable exits verified. No returns recomputed."}
    (path.with_suffix(".json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Publish compact, reproducible coverage summaries from audited archives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="binance_usdt_2023_2026")
    args = parser.parse_args()
    source = ROOT / "outputs" / f"historical_prices_{args.tag}_content.csv"
    protocol = ROOT / "outputs" / f"historical_prices_{args.tag}_content_protocol.json"
    metadata = json.loads(protocol.read_text(encoding="utf-8"))
    if metadata["status"] != "completed":
        raise ValueError("Content audit is incomplete")
    bars = pd.read_csv(source)
    if len(bars) != metadata["archives"] or not bars.status.eq("parsed").all():
        raise ValueError("Audit output does not match protocol")
    bars["year"] = bars.month.str[:4]
    bars["has_positive_quote"] = bars.positive_quote_rows.gt(0)
    annual = bars.groupby("year", as_index=False).agg(
        archives=("symbol", "size"), archived_names=("symbol", "nunique"),
        positive_quote_archives=("has_positive_quote", "sum"),
        hourly_rows=("rows", "sum"), positive_quote_rows=("positive_quote_rows", "sum"),
        zero_quote_rows=("zero_quote_rows", "sum"),
        internal_gaps_over_1h=("internal_gaps_over1h", "sum"))
    active = bars.loc[bars.has_positive_quote].groupby("year").symbol.nunique()
    annual["names_with_positive_quote"] = annual.year.map(active).fillna(0).astype(int)
    annual["zero_quote_archives"] = annual.archives - annual.positive_quote_archives
    annual["zero_quote_row_fraction"] = annual.zero_quote_rows / annual.hourly_rows
    destination = ROOT / "docs" / "results"
    destination.mkdir(parents=True, exist_ok=True)
    annual.to_csv(destination / "usdt_archive_coverage_2023_2026.csv", index=False)
    print(annual.to_string(index=False))


if __name__ == "__main__":
    main()

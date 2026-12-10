"""Inspect factor metadata or calculate matched, cross-sectional redundancy."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from crypto_alpha.factor_registry import FAMILIES, load_registry, rank_correlations

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("catalog", help="Export metadata as JSON")
    catalog.add_argument("--family", choices=sorted(FAMILIES))
    catalog.add_argument("--id")
    compare = commands.add_parser("correlations", help="Audit existing features on matched rows")
    compare.add_argument("--panel", type=Path, required=True, help="CSV or parquet")
    compare.add_argument("--factors", nargs="+", required=True)
    compare.add_argument("--min-assets", type=int, default=5)
    args = parser.parse_args()
    records = load_registry(ROOT / "config/factor_registry.json")
    if args.command == "catalog":
        if args.id and args.id not in records:
            parser.error(f"Unknown factor: {args.id}")
        result = [
            asdict(spec) for spec in records.values()
            if (not args.id or spec.id == args.id)
            and (not args.family or spec.family == args.family)
        ]
    else:
        unknown = set(args.factors) - records.keys()
        if unknown:
            parser.error(f"Unknown factors: {sorted(unknown)}")
        reader = pd.read_parquet if args.panel.suffix == ".parquet" else pd.read_csv
        result = rank_correlations(reader(args.panel), args.factors, args.min_assets)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

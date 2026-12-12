"""Inspect factor metadata or calculate matched, cross-sectional redundancy."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from crypto_alpha.factor_registry import FAMILIES, load_registry, rank_correlations
from crypto_alpha.shock_dashboard import RECEIPT_BASES, render_dashboard
from crypto_alpha.shock_ledger import outcome_ledger
from crypto_alpha.single_coin_shock import replay

ROOT = Path(__file__).resolve().parents[1]


def _chunked_sha256(data) -> str:
    sha = hashlib.sha256()
    for chunk in iter(lambda: data.read(1 << 20), b""):
        sha.update(chunk)
    return sha.hexdigest()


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
    shock_commands = {
        "shock-replay": ("Replay single-coin calm-to-shock events", replay),
        "shock-outcomes": ("Replay single-coin price and hypothetical cost outcomes", outcome_ledger),
        "shock-dashboard": ("Export a read-only single-coin research dashboard", outcome_ledger),
    }
    for name, (help_text, _) in shock_commands.items():
        shock = commands.add_parser(name, help=help_text)
        shock.add_argument("--minutes", type=Path, required=True, help="Audited minute CSV or parquet")
        shock.add_argument("--as-of", required=True, help="Timestamp with explicit time zone")
        if name == "shock-dashboard":
            shock.add_argument("--output", type=Path, required=True, help="New HTML file to create")
            shock.add_argument("--receipt-basis", choices=RECEIPT_BASES, default="unspecified")
    args = parser.parse_args()
    if args.command in shock_commands:
        try:
            with args.minutes.open("rb") as data:
                digest = _chunked_sha256(data)
                data.seek(0)
                reader = pd.read_parquet if args.minutes.suffix.lower() == ".parquet" else pd.read_csv
                result = shock_commands[args.command][1](reader(data), args.as_of)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        result["input_sha256"] = digest
        if args.command == "shock-dashboard":
            if args.output.suffix.lower() != ".html":
                parser.error("Dashboard output needs an .html extension")
            try:
                html = render_dashboard(result, args.receipt_basis)
                with args.output.open("x", encoding="utf-8") as stream:
                    stream.write(html)
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
            print(args.output)
            return
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return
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

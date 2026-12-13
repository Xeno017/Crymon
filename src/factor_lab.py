"""Inspect factor metadata or calculate matched, cross-sectional redundancy."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from crypto_alpha.dashboard_audit import dashboard_audit
from crypto_alpha.event_ml import evaluate
from crypto_alpha.factor_registry import FAMILIES, load_registry, rank_correlations
from crypto_alpha.long_rebound import long_rebound_study
from crypto_alpha.shock_dashboard import RECEIPT_BASES, render_dashboard, render_long_dashboard
from crypto_alpha.shock_inputs import write_inputs
from crypto_alpha.shock_ledger import outcome_ledger
from crypto_alpha.single_coin_shock import replay

ROOT = Path(__file__).resolve().parents[1]


def _chunked_sha256(data) -> str:
    sha = hashlib.sha256()
    for chunk in iter(lambda: data.read(1 << 20), b""):
        sha.update(chunk)
    return sha.hexdigest()


def _train_long(minutes: pd.DataFrame, as_of: str) -> dict:
    return evaluate(long_rebound_study(minutes, as_of))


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
        "shock-long-study": ("Audit long-only rebound paths on one symbol", long_rebound_study),
        "shock-train": ("Run fixed long-only ML benchmarks on one symbol", _train_long),
        "shock-dashboard": ("Export a read-only single-coin research dashboard", outcome_ledger),
    }
    for name, (help_text, _) in shock_commands.items():
        shock = commands.add_parser(name, help=help_text)
        shock.add_argument("--minutes", type=Path, required=True, help="Audited minute CSV or parquet")
        shock.add_argument("--as-of", required=True, help="Timestamp with explicit time zone")
        if name == "shock-dashboard":
            shock.add_argument("--output", type=Path, required=True, help="New HTML file to create")
            shock.add_argument("--receipt-basis", choices=RECEIPT_BASES, default="unspecified")
            shock.add_argument("--audit", type=Path, help="Matching shock-prepare audit.json")
            shock.add_argument("--study", choices=("price-response", "long-only"), default="price-response")
    ingest = commands.add_parser("shock-prepare", help="Audit offline spot archives for replay")
    ingest.add_argument("--manifest", type=Path, required=True, help="Pinned local Binance ZIP manifest")
    ingest.add_argument("--output-dir", type=Path, required=True, help="New minute evidence directory")
    args = parser.parse_args()
    if args.command == "shock-prepare":
        try:
            result = write_inputs(args.manifest, args.output_dir)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return
    if args.command in shock_commands:
        try:
            with args.minutes.open("rb") as data:
                digest = _chunked_sha256(data)
                data.seek(0)
                reader = pd.read_parquet if args.minutes.suffix.lower() == ".parquet" else pd.read_csv
                minutes = reader(data)
            if args.command == "shock-dashboard" and args.audit:
                if args.minutes.suffix.lower() != ".parquet" or args.receipt_basis == "recorded":
                    raise ValueError("A minute audit requires Parquet with modeled archive receipts")
                audit = dashboard_audit(args.audit, minutes, digest, args.as_of)
                args.receipt_basis = "modeled"
            else:
                audit = None
            research = shock_commands[args.command][1]
            long_view = args.command == "shock-dashboard" and args.study == "long-only"
            result = (long_rebound_study if long_view else research)(minutes, args.as_of)
            if audit is not None:
                result["minute_audit"] = audit
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        except ImportError:
            parser.error("Install .[research-ml] to run model training")
        result["input_sha256"] = digest
        if args.command == "shock-dashboard":
            if args.output.suffix.lower() != ".html":
                parser.error("Dashboard output needs an .html extension")
            try:
                render = render_long_dashboard if long_view else render_dashboard
                html = render(result, args.receipt_basis)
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

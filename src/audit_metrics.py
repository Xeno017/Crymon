"""Stream metrics by asset; audit coverage and cache explicit timing assumptions."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from crypto_alpha.metrics import FIELDS, align_metrics, read_metrics, validate_metrics_manifest
from research_derivatives import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--tag", default="metrics_full")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--download-manifest", default="metrics_downloads.csv")
    args = parser.parse_args()
    symbols = args.symbols or json.loads((ROOT / "config/research.json").read_text())["symbols"]
    manifest, fingerprint = None, None
    if args.cache:
        manifest = pd.read_csv(ROOT / "outputs" / args.download_manifest)
        fingerprint = validate_metrics_manifest(manifest, symbols, args.start, args.end)
    grid = pd.date_range(args.start, pd.Timestamp(args.end) + pd.Timedelta(hours=23), freq="h", tz="UTC")
    outputs = {delay: {field: pd.DataFrame(index=grid, columns=symbols, dtype=float)
                       for field in FIELDS} for delay in (10, 60)}
    audits, coverage = [], []
    for symbol in symbols:
        raw, audit = read_metrics(ROOT / "data/derivatives/metrics", [symbol], args.start, args.end)
        audits.append(audit)
        for delay in (10, 60):
            aligned = align_metrics(raw, grid, [symbol], assumed_delay_minutes=delay)
            for field in FIELDS:
                outputs[delay][field][symbol] = aligned[field][symbol]
            coverage.append({"symbol": symbol, "assumed_delay_minutes": delay,
                "positive_oi_hour_fraction": aligned["sum_open_interest"][symbol].notna().mean(),
                "all_fields_hour_fraction": pd.concat([f[symbol] for f in aligned.values()], axis=1).notna().all(axis=1).mean()})
        print(f"Audited {symbol}: {len(raw)} source rows", flush=True)
    out = ROOT / "outputs"
    pd.concat(audits).to_csv(out / f"{args.tag}_files.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / f"{args.tag}_coverage.csv", index=False)
    if args.cache:
        file_audit = pd.concat(audits)
        actual_files = set(zip(file_audit.symbol, file_audit.day))
        verified = manifest.loc[manifest.status == "verified"]
        if actual_files != set(zip(verified.symbol, verified.month)):
            raise ValueError("Audited metrics files do not match the verified download manifest")
        for delay, fields in outputs.items():
            for field, frame in fields.items():
                frame.to_csv(ROOT / f"data/derivatives/{args.tag}_{delay}m_{field}.csv.gz", compression="gzip")
        (ROOT / f"data/derivatives/{args.tag}_cache.json").write_text(json.dumps({
            "source_fingerprint": fingerprint, "symbols": symbols, "start": args.start, "end": args.end,
            "delays": [10, 60], "staleness_minutes": 20,
            "source_file_count": len(actual_files), "fields": FIELDS
        }, indent=2), encoding="utf-8")
    print(pd.DataFrame(coverage).groupby("assumed_delay_minutes").mean(numeric_only=True), flush=True)


if __name__ == "__main__":
    main()

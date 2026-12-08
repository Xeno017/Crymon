"""Verified public5-minute open-interest and positioning archives."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from download_derivatives import ROOT, download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tag", default="metrics_downloads")
    args = parser.parse_args()
    symbols = args.symbols or json.loads((ROOT / "config/research.json").read_text())["symbols"]
    jobs = [(s, d.strftime("%Y-%m-%d"), "metrics") for s in symbols
            for d in pd.date_range(args.start, args.end, freq="D")]
    manifest_path = ROOT / "outputs" / f"{args.tag}.csv"
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, *job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records.append(record)
            if i % 100 == 0 or i == len(jobs):
                pd.DataFrame(records).to_csv(manifest_path, index=False)
                print(f"Verified/downloaded {i}/{len(jobs)}; "
                      f"errors={sum(r['status']=='error' for r in records)}; "
                      f"unavailable={sum(r['status']=='unavailable' for r in records)}", flush=True)
    print(pd.DataFrame(records).groupby("status").size(), flush=True)
    if any(r["status"] == "error" for r in records):
        raise RuntimeError("Archive errors; inspect manifest before research")


if __name__ == "__main__":
    main()

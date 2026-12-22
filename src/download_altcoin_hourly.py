"""Verified 2025–2026 hourly futures archives for the disclosed case sample."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from download_derivatives import ROOT, download


def main():
    source = pd.read_csv(ROOT / "outputs/altcoin_daily_downloads.csv")
    if not source.status.eq("verified").all() or source.duplicated(["symbol", "month"]).any():
        raise ValueError("Daily case-sample manifest incomplete")
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = {pool.submit(download, row.symbol, row.month, "klines",
                            ROOT / "data/altcoin_hourly"): (row.symbol, row.month)
                for row in source.itertuples(index=False)}
        for i, future in enumerate(as_completed(jobs), 1):
            rows.append(future.result())
            if i % 100 == 0 or i == len(jobs):
                pd.DataFrame(rows).to_csv(ROOT / "outputs/altcoin_hourly_downloads.csv", index=False)
                print(f"{i}/{len(jobs)} verified={sum(r['status']=='verified' for r in rows)}",
                      flush=True)
    manifest = pd.DataFrame(rows).sort_values(["symbol", "month"])
    manifest.to_csv(ROOT / "outputs/altcoin_hourly_downloads.csv", index=False)
    print(manifest.status.value_counts().to_string(), flush=True)
    if not manifest.status.eq("verified").all():
        raise RuntimeError("Incomplete hourly case source")


if __name__ == "__main__":
    main()

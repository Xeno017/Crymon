"""Repair the observed 2023-02-24 monthly mark-price hole from official dailies."""
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from download_derivatives import ROOT, download


def main():
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    # ARB had no tradable history on this date; do not request pre-listing data.
    jobs = [(s, "2023-02-24", "markPriceKlines") for s in symbols if s != "ARBUSDT"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda job: download(*job), jobs))
    pd.DataFrame(rows).to_csv(ROOT / "outputs/mark_repair_manifest.csv", index=False)
    print(pd.DataFrame(rows).groupby("status").size())
    if any(row["status"] != "verified" for row in rows):
        raise RuntimeError("Official daily repair incomplete")


if __name__ == "__main__":
    main()

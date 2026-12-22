"""Offline audit. Run from the root of the project or the extracted bundle."""

import csv
import gzip
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/results/net_alpha/cascade"


def check():
    with gzip.open(OUT / "candidate_fills.csv.gz", "rt", encoding="utf-8") as fh:
        fills = list(csv.DictReader(fh))
    for f in fills:
        net = float(f["gross"]) - sum(float(f[k]) for k in ("fee", "slip", "paid", "reserve"))
        if not math.isclose(net, float(f["net"]), abs_tol=1e-9):
            raise ValueError(f["t"])
    with (OUT / "candidate.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trades = [
                f for f in fills if f["source"] == row["source"] and f["delay"] == row["delay"]
            ]
            if row["period"] == "recent":
                trades = [f for f in trades if f["day"][:4] >= "2025"]
            elif row["period"] != "all":
                trades = [f for f in trades if f["day"][:4] == row["period"]]
            if len(trades) != int(row["trades"]):
                raise ValueError("Trade count mismatch")
            for key in ("net", "gross", "fee", "slip", "paid", "reserve", "turnover"):
                value = math.fsum(float(f[key]) for f in trades) / 10000.0
                if not math.isclose(value, float(row[key]), abs_tol=1e-10):
                    raise ValueError(f"Mismatch in {key}")
    print("Reconciled", len(fills), "fills including all scenarios")


if __name__ == "__main__":
    check()

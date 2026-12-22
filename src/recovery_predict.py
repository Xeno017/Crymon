"""Offline score replay from Binance UM one-minute klines, without loading any outcomes."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from minute_recovery import M, candidates, confirm, five_minutes
from recovery_card import CARD, DEC, probability
from recovery_events import RESULTS, digest
from recovery_forecast import features
from recovery_source import clean


def score(raw, symbol, asof, start):
    if not re.fullmatch("[A-Z0-9]+USDT", symbol):
        raise ValueError("Use one USDT symbol")
    if (asof.tz is None or start.tz is None or asof != asof.floor("5min")
            or start != start.floor("5min") or asof-start < 200*M):
        raise ValueError("Use explicit UTC offsets, aligned 5m boundaries and >=200 minutes")
    card = json.loads(CARD.read_text())
    if digest(DEC) != card["protocol"]:
        raise ValueError("Training protocol mismatch")
    comparator = json.loads((RESULTS / "risk_comparators.json").read_text())
    grid = pd.date_range(start, asof, freq="min", inclusive="left", tz="UTC")
    # Even if later rows are present in the source, do not pass them to the signal code.
    raw = raw.loc[raw.open_time.between(grid[0].value//10**6, asof.value//10**6, inclusive="left")]
    if raw.empty:
        raise ValueError("No input in requested window")
    b = clean(raw, grid).assign(mc=np.nan)
    c = five_minutes(b)
    formed = candidates(c)
    keep = []
    for t in formed.index:
        if not keep or t-keep[-1] >= 70*M:
            keep.append(t)
    f = confirm(formed.loc[formed.index.isin(keep)], c)
    z = features(f.rename_axis("detected").reset_index(), True)
    z = z[(z.arm == "ordinary") & z.confirmed & (z.detected >= start+195*M)].copy()
    if (z.decision > asof).any():
        raise ValueError("Unobservable confirmation")
    z["symbol"] = symbol
    z["baseline"] = probability(z, card["baseline"])
    z["base_raw"] = probability(z, comparator["base_raw"])
    z["range"] = probability(z, card["range"])
    z["higher_risk"] = z["range"] >= card["range"]["cutoff"]
    return z[["decision", "symbol", "baseline", "base_raw", "range", "higher_risk", "range_ratio"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("symbol")
    p.add_argument("file", type=Path, help="One CSV or ZIP with Binance headers and millisecond timestamps")
    p.add_argument("--start", required=True, help="Fixed UTC origin for warm-up and cooldown")
    p.add_argument("--asof", required=True, help="Exclude all bars opening at or after this instant")
    args = p.parse_args()
    out = score(pd.read_csv(args.file), args.symbol, pd.Timestamp(args.asof).tz_convert("UTC"),
                pd.Timestamp(args.start).tz_convert("UTC"))
    print(out.to_csv(index=False), end="")


if __name__ == "__main__":
    main()

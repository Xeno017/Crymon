"""Rank observed hourly shocks from a closed-bar panel without reading future outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recovery_events import FIELDS, PLAN, detect, rms
from recovery_peers import DESIGN

H = pd.Timedelta(hours=1)


def rank(features, minimum):
    z = features.sort_values(["decision", "symbol"]).copy()
    if z.duplicated(["decision", "symbol"]).any():
        raise ValueError("Duplicate score")
    z["breadth"] = z.groupby("decision").symbol.transform("size")
    z = z[z.breadth >= minimum].copy()
    z["simple"] = -z.pre_ret
    z["standardized"] = z.simple/z.vol
    for col in ("simple", "standardized"):
        z[col+"_rank"] = z.groupby("decision")[col].rank(ascending=False, method="average")
    cols = ["decision", "symbol", "breadth", "simple", "simple_rank", "standardized", "standardized_rank"]
    return z[cols].sort_values(["decision", "simple_rank", "symbol"]).reset_index(drop=True)


def score(raw, start, asof):
    if (start.tz is None or asof.tz is None or start.floor("h") != start or asof.floor("h") != asof
            or asof-start < 171*H):
        raise ValueError("Aligned UTC times and at least 171 closed hours required")
    grid = pd.date_range(start, asof, freq="h", tz="UTC", inclusive="left")
    f = raw[raw.open_time.between(start.value//10**6, asof.value//10**6, inclusive="left")].copy()
    f["time"] = pd.to_datetime(f.open_time, utc=True, unit="ms")
    if (not f.symbol.str.fullmatch("[A-Z0-9]+USDT").all() or f.symbol.isna().any()
            or f.duplicated(["symbol", "time"]).any() or not f.time.isin(grid).all()
            or ("close_time" in f and not (f.close_time-f.open_time).eq(3599999).all())):
        raise ValueError("Invalid symbol, clock or duplicate")
    active = (f["count"].gt(0) & f.quote_volume.gt(0) & f.low.gt(0)
              & f.open.between(f.low, f.high) & f.close.between(f.low, f.high)
              & np.isfinite(f[FIELDS]).all(axis=1) & f.taker_buy_quote_volume.between(0, f.quote_volume))
    by_symbol = {s: g.set_index("time")[FIELDS].reindex(grid) for s, g in f[active].groupby("symbol")}
    if "BTCUSDT" not in by_symbol or len(by_symbol) < DESIGN["min_names"]:
        raise ValueError("Expected BTCUSDT and at least ten active contracts for the common-shock panel")
    btc = by_symbol["BTCUSDT"].copy()
    btc["fast"], btc["slow"] = rms(btc, 24), rms(btc, 168)
    plan = json.loads(PLAN.read_text())
    rows = []
    for symbol, b in by_symbol.items():
        events = detect(b, btc, plan)
        if not events.empty:
            rows.append(events.loc[events.observable & events.decision.le(asof),
                                   ["decision", "pre_ret", "vol"]].assign(symbol=symbol))
    features = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["decision", "symbol", "pre_ret", "vol"])
    return rank(features, DESIGN["min_names"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="CSV, zipped CSV or Parquet with symbol and Binance 1h fields")
    parser.add_argument("--start", required=True, help="Keep identical start to reproduce cooldown history")
    parser.add_argument("--asof", required=True, help="UTC exclusive bar-open cutoff")
    args = parser.parse_args()
    reader = pd.read_parquet if args.file.suffix == ".parquet" else pd.read_csv
    results = score(reader(args.file), pd.Timestamp(args.start).tz_convert("UTC"),
                    pd.Timestamp(args.asof).tz_convert("UTC"))
    print(results.to_csv(index=False), end="")


if __name__ == "__main__":
    main()

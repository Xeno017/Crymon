"""Collect only the minutes needed for a delayed entry and its controls."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from cascade_minute import MONTHS, OUT, settlement
from cascade_test import TRUE_START, TRUE_STOP, rules, select
from recovery_source import archive


def cohort():
    x = pd.read_parquet(OUT / "events.parquet")
    x = x[
        x.t.between(
            TRUE_START + pd.Timedelta(hours=1), TRUE_STOP + pd.Timedelta(hours=20, minutes=59)
        )
    ]
    y = select(x, rules(x, True)["cascade"]).copy()
    y["event"] = y.t
    y["entry"] = y.t.dt.floor("h") + pd.Timedelta(hours=3, minutes=1)
    return y


def collect(job):
    s, y, hashes = job
    bars = []
    for m in MONTHS:
        b, sha = archive(s, m, "klines")
        if sha != hashes.loc[(s, m)]:
            raise ValueError("Changed minute source")
        bars.append(b)
    a = pd.concat(bars, ignore_index=True)
    a.index = pd.to_datetime(a.open_time, unit="ms", utc=True)
    hours = pd.date_range("2026-07-01", "2026-09-01", freq="h", tz="UTC")
    cash = settlement(s, MONTHS, hours)
    z = y[["event", "symbol", "side", "entry", "ratio", "ret", "sigma"]].copy()
    z["t"] = z.entry - pd.Timedelta(minutes=1)
    for offset in (1, 16, 61):
        bar = a.reindex(z.t + pd.Timedelta(minutes=offset))
        bar = bar.where(
            (bar.close_time - bar.open_time == 59999) & (bar.low > 0) & (bar.quote_volume > 0)
        )
        for key, v in {
            "p": bar.open,
            "v": bar.quote_volume,
            "buy_v": bar.taker_buy_quote_volume,
            "buy_px": bar.taker_buy_quote_volume / bar.taker_buy_volume,
            "sell_px": (bar.quote_volume - bar.taker_buy_quote_volume)
            / (bar.volume - bar.taker_buy_volume),
        }.items():
            z[key + str(offset)] = v.replace([np.inf, -np.inf], np.nan).to_numpy()
    z["cash1_15"] = 0.0
    z["cash1_60"] = cash.reindex(z.t + pd.Timedelta(hours=1)).to_numpy()
    return z


def main():
    y = cohort()
    hashes = pd.read_csv(OUT / "minutes.csv").set_index(["symbol", "month"]).sha256
    jobs = [(s, g, hashes) for s, g in y.groupby("symbol")]
    results = []
    with ThreadPoolExecutor(5) as p:
        for i, z in enumerate(p.map(collect, jobs), 1):
            results.append(z)
            if i % 20 == 0:
                print(i, len(jobs), flush=True)
    pd.concat(results).sort_index().to_parquet(OUT / "wait_prices.parquet", compression="zstd")


if __name__ == "__main__":
    main()

"""Verified one-minute proxy fills for public liquidation snapshots."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from cascade_archive import OUT
from net_alpha_data import CACHE, SOURCE, frames
from net_alpha_execution import schedule
from recovery_source import archive

START = pd.Timestamp("2026-07-13", tz="UTC")
END = pd.Timestamp("2026-08-07", tz="UTC")
MONTHS = ["2026-07", "2026-08"]
CLOCK = pd.date_range(START, END, freq="5min", inclusive="left")


def settlement(s, months, hours):
    rate = pd.Series(np.nan, index=hours)
    mark = rate.copy()
    with sqlite3.connect(SOURCE.as_uri() + "?mode=ro", uri=True) as db:
        for m, x in frames(db, s, "fundingRate"):
            if m in months:
                a = schedule(x, m)
                if a is not None:
                    grid = pd.date_range(m + "-01", periods=len(a), freq="h", tz="UTC")
                    rate.update(pd.Series(a, index=grid))
        for m, x in frames(db, s, "markPriceKlines"):
            if m in months:
                t = pd.to_datetime(x.open_time, unit="ms", utc=True)
                mark.update(pd.Series(x.open.where(x.open > 0).to_numpy(), index=t))
    return (rate * mark).where(rate.ne(0), 0.0)


def extract(s, eligible, liq, start=START, end=END, months=MONTHS):
    bars, hashes = [], []
    for month in months:
        b, sha = archive(s, month, "klines")
        bars.append(b)
        hashes.append(dict(symbol=s, month=month, sha256=sha))
    b = pd.concat(bars, ignore_index=True)
    b.index = pd.to_datetime(b.open_time, unit="ms", utc=True)
    idx = pd.date_range(
        start - pd.Timedelta(days=1), end + pd.Timedelta(minutes=68), freq="min", tz="UTC"
    )
    clock = pd.date_range(start, end, freq="5min", inclusive="left")
    b = b.reindex(idx)
    b = b.where(
        (b.close_time - b.open_time == 59999)
        & (b.low > 0)
        & (b.quote_volume > 0)
        & (b["count"] > 0)
    )
    g = b.resample("5min")
    q = g.quote_volume.sum(min_count=5)
    op, cl = b.open.iloc[::5], b.close.shift(-4).iloc[::5]
    hi, lo = g.high.max(), g.low.min()
    ret = np.log(cl / op)
    sigma = ret.shift().rolling(288, min_periods=280).std().clip(lower=0.001)
    v = q.shift().rolling(288, min_periods=280).median()
    events = pd.DataFrame(
        dict(
            ret=ret,
            sigma=sigma,
            ratio=q / v,
            volume=q,
            buy=g.taker_buy_quote_volume.sum() / q,
            high=hi / op - 1,
            low=lo / op - 1,
            recovery=(cl - lo) / (hi - lo),
            past=np.log(op / op.shift(12)),
        )
    ).reindex(clock)
    events["eligible"] = clock.floor("D").isin(eligible)
    for side in ["long", "short"]:
        a = liq[liq.event.eq(side + "_liquidated")].set_index("t")
        events[side] = a["sum"].reindex(CLOCK, fill_value=0.0)
        events[side + "_n"] = a["size"].reindex(CLOCK, fill_value=0)
    keep = (
        (events.ret.abs() >= 0.005) & (events.ret.abs() >= 2 * events.sigma) & (events.ratio >= 2)
    ) | (((events.low <= -0.01) | (events.high >= 0.01)) & (events.ratio >= 3))
    keep |= ((events.long >= 10000) & (events.long_n >= 3)) | (
        (events.short >= 10000) & (events.short_n >= 3)
    )
    events = events[events.eligible & keep & events.ratio.notna()].copy()
    hours = idx[idx.minute == 0]
    cash = settlement(s, months, hours)
    for offset in (6, 8, 11, 13, 21, 23, 66, 68):
        t = events.index + pd.Timedelta(minutes=offset)
        bar = b.loc[t]
        for key, a in {
            "p": bar.open,
            "v": bar.quote_volume,
            "buy_v": bar.taker_buy_quote_volume,
            "buy_px": bar.taker_buy_quote_volume / bar.taker_buy_volume,
            "sell_px": (bar.quote_volume - bar.taker_buy_quote_volume)
            / (bar.volume - bar.taker_buy_volume),
        }.items():
            events[key + str(offset)] = a.replace([np.inf, -np.inf], np.nan).to_numpy()
    for lag in [6, 8]:
        t = events.index + pd.Timedelta(minutes=lag)
        nxt = t.floor("h") + pd.Timedelta(hours=1)
        for hold in [5, 15, 60]:
            events[f"cash{lag}_{hold}"] = np.where(
                nxt <= t + pd.Timedelta(minutes=hold), cash.reindex(nxt).to_numpy(), 0.0
            )
    return events.rename_axis("t").reset_index().assign(symbol=s), hashes


def main():
    a = pd.read_parquet(OUT / "snapshots.parquet").reset_index()
    x = pd.read_parquet(CACHE / "signals.parquet")
    x = x[x.day.between(START, END, inclusive="left") & x.eligible]
    jobs = [(s, g.day, a[a.symbol.eq(s)]) for s, g in x.groupby("symbol")]
    tables, hashes = [], []
    with ThreadPoolExecutor(4) as pool:
        for i, (table, h) in enumerate(pool.map(lambda args: extract(*args), jobs), 1):
            tables.append(table)
            hashes.extend(h)
            if i % 20 == 0:
                print(i, flush=True)
    pd.concat(tables).to_parquet(OUT / "events.parquet", index=False, compression="zstd")
    pd.DataFrame(hashes).to_csv(OUT / "minutes.csv", index=False)


if __name__ == "__main__":
    main()

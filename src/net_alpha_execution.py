"""Execution clocks and funding cash. Missing settlement schedules remain distinguishable."""
import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from net_alpha_data import CACHE, RESULTS, SOURCE, frames, universe
from net_alpha_features import BARS, DAYS, GRID
from recovery_costs import HOUR, settlement_grid, span
from recovery_events import digest


def schedule(rates, m):
    t = rates.calc_time.to_numpy(np.int64)
    if len(t) < 1 or (t % HOUR >= 60_000).any():
        return None
    return settlement_grid(t//HOUR, rates.funding_interval_hours.to_numpy(),
                           rates.last_funding_rate.to_numpy(float), *span(m), True)


def daily(bars, funding, mark, lag):
    # At hour lag the stated open is a proxy, never a guarantee of tradeability.
    n = len(bars)//24
    if n*24 != len(bars):
        raise ValueError("Daily clock misalignment")
    p = bars.open.to_numpy(float)
    cash = np.where(funding == 0, 0., funding*mark)
    def matrix(values, h=lag):
        return np.r_[values[h:], np.full(h, np.nan)].reshape(n, 24)
    def sum_if_known(values, h=lag):
        return matrix(values, h).sum(axis=1)
    day = pd.DataFrame(index=bars.index[::24])
    day["px"] = p[lag::24]
    day["end"] = day.px.shift(-1)
    day["cash"] = sum_if_known(cash)
    day["late_cash"] = sum_if_known(cash, lag+1)
    day["rate"] = sum_if_known(funding)
    day["gross_return"] = day.end / day.px-1.
    day["inactive"] = ~np.isfinite(matrix(p)).all(axis=1)
    day["hour_low"] = matrix(bars.low.to_numpy()).min(axis=1)
    day["hour_high"] = matrix(bars.high.to_numpy()).max(axis=1)
    day["mark"] = mark[lag::24]
    return day


def one(s, proxy):
    bars = pd.read_parquet(BARS / f"{s}.parquet").reindex(GRID)
    rate = np.full(len(GRID), np.nan)
    mark = bars.open.to_numpy(float) if proxy else np.full(len(GRID), np.nan)
    with sqlite3.connect(SOURCE.as_uri()+"?mode=ro", uri=True, timeout=40) as db:
        for m, raw in frames(db, s, "fundingRate"):
            a = schedule(raw, m)
            if a is not None:
                start = span(m)[0]-GRID[0].value//10**6//HOUR
                rate[start:start+len(a)] = a
        if not proxy:
            for m, raw in frames(db, s, "markPriceKlines"):
                t = pd.to_datetime(raw.open_time, unit="ms", utc=True)
                if t.duplicated().any() or not t.isin(GRID).all() or not t.dt.strftime("%Y-%m").eq(m).all():
                    raise ValueError("Mark clock mismatch")
                valid = (raw.open.between(raw.low, raw.high) & (raw.low > 0) & np.isfinite(raw.open)
                         & (raw.close_time-raw.open_time == 3599999))
                mark[GRID.get_indexer(t[valid])] = raw.open[valid].to_numpy()
    frames_out = []
    for lag in (1, 5):
        d = daily(bars, rate, mark, lag)
        d = d[d.px.notna() | d.end.notna()].assign(symbol=s, lag=lag)
        frames_out.append(d.rename_axis("day").reset_index())
    return pd.concat(frames_out, ignore_index=True)


def main(proxy):
    inv = universe()
    inv = inv[inv.symbol != "PAXGUSDT"]
    with sqlite3.connect(SOURCE) as db:
        for kind in (["fundingRate"] if proxy else ["fundingRate", "markPriceKlines"]):
            have = set(db.execute("select symbol,month from items where kind=?", (kind,)))
            missing = set(zip(inv.symbol, inv.month)) - have
            if missing:
                raise RuntimeError(f"{len(missing)} {kind} files pending")
    accum = []
    with ThreadPoolExecutor(3) as pool:
        for k, x in enumerate(pool.map(lambda s: one(s, proxy), sorted(inv.symbol.unique())), 1):
            accum.append(x)
            if k % 100 == 0:
                print(k, flush=True)
    panel = pd.concat(accum, ignore_index=True)
    if not panel.day.isin(DAYS).all() or panel.duplicated(["day", "symbol", "lag"]).any():
        raise ValueError("Unexpected execution rows")
    name = "execution_proxy" if proxy else "execution"
    path = CACHE / f"{name}.parquet"
    panel.to_parquet(path, compression="zstd", index=False)
    info = dict(script=digest(Path(__file__)), sha=digest(path), proxy=proxy, rows=len(panel),
                valid=int(panel.cash.notna().sum()), symbols=panel.symbol.nunique())
    (RESULTS/f"{name}.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proxy", action="store_true")
    main(p.parse_args().proxy)

"""Separate 2021–22 reverse-time robustness sample. No coefficient fit on earlier returns."""
import io
import re
import sqlite3
import zipfile

import numpy as np
import pandas as pd

from net_alpha_data import CACHE, RESULTS, retrieve
from net_alpha_execution import daily, schedule
from net_alpha_features import daily_features
from recovery_backcast import parse
from recovery_costs import HOUR, span
from recovery_events import ROOT
from recovery_settlements import check

DB = CACHE/"early.sqlite"
GRID = pd.date_range("2021-01-01", "2023-01-01", inclusive="left", freq="h", tz="UTC")


def roster():
    keys = [key for p in (ROOT/"data/inventory/binance_usdt_2023_2026").glob("*.xml")
            for key in re.findall(r"<Key>([^<]+-1h-202[12]-..\.zip)</Key>", p.read_text(encoding="utf-8"))]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate source list")
    excluded = ["BLUEBIRDUSDT", "DEFIUSDT", "BTCDOMUSDT", "FOOTBALLUSDT"]
    return sorted((k.split("/")[-3], k[-11:-4]) for k in keys if k.split("/")[-3] not in excluded)


def fill():
    from concurrent.futures import ThreadPoolExecutor
    pairs = roster()
    if not pairs:
        raise ValueError("Local historical inventory snapshot required")
    with sqlite3.connect(DB) as db:
        db.execute("create table if not exists files(symbol text, month text, kind text, sha text, zip blob, "
                   "primary key(symbol,month,kind))")
        existing = set(db.execute("select symbol,month,kind from files"))
        jobs = [(s, m, kind) for s, m in pairs for kind in ("klines", "fundingRate", "markPriceKlines")
                if (s, m, kind) not in existing]
        print("Needed", len(jobs), flush=True)
        with ThreadPoolExecutor(2) as pool:
            for i, row in enumerate(pool.map(retrieve, jobs), 1):
                if row[3] != "retry":
                    db.execute("insert into files values(?,?,?,?,?)", row)
                if i % 25 == 0:
                    db.commit()
                if i % 500 == 0:
                    print("sources", i, flush=True)
        db.commit()
        table = pd.read_sql_query("select symbol,month,kind,sha from files", db)
    if len(table) != len(pairs)*3:
        raise ValueError("Retry incomplete early files")
    table.to_csv(RESULTS/"early_sources.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    return sorted(set(s for s, m in pairs))


def read(db, s):
    raw = []
    rates, marks = np.full(len(GRID), np.nan), np.full(len(GRID), np.nan)
    for m, k, sha, blob in db.execute("select month,kind,sha,zip from files where symbol=? order by month", (s,)):
        if sha == "absent":
            if k == "klines":
                raise ValueError(f"Price month missing {s} {m}")
            continue
        name = f"{s}-{'fundingRate' if k == 'fundingRate' else '1h'}-{m}.zip"
        check(blob, sha, name)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            content = z.read(z.namelist()[0])
        if k == "fundingRate":
            r = schedule(pd.read_csv(io.BytesIO(content)), m)
            if r is not None:
                a = span(m)[0]-GRID[0].value//10**6//HOUR
                rates[a:a+len(r)] = r
        else:
            bars = parse(content)
            bars.index = pd.to_datetime(bars.pop("open_time"), unit="ms", utc=True)
            if (not bars.index.isin(GRID).all() or bars.index.has_duplicates
                    or not bars.index.strftime("%Y-%m").isin([m]).all()):
                raise ValueError(f"Bad clock {s} {m}")
            good = (bars.low > 0) & bars.open.between(bars.low, bars.high) & bars.close.between(bars.low, bars.high)
            if k == "klines":
                good &= ((bars.quote_volume > 0) & (bars["count"] > 0)
                         & bars.taker_buy_quote_volume.between(0, bars.quote_volume))
                raw.append(bars[good])
            else:
                marks[GRID.get_indexer(bars.index[good])] = bars.open[good]
    return pd.concat(raw).reindex(GRID), rates, marks


def main():
    symbols = fill()
    with sqlite3.connect(DB) as db:
        btc = read(db, "BTCUSDT")[0]
        prices, signals = [], []
        for i, symbol in enumerate(symbols, 1):
            b, rate, mark = read(db, symbol)
            d = daily_features(b, btc)
            signals.append(d[d.valid].assign(symbol=symbol, cohort="early").rename_axis("day").reset_index())
            for h in [1, 5]:
                q = daily(b, rate, mark, h)
                prices.append(q[q.px.notna()].assign(symbol=symbol, lag=h).rename_axis("day").reset_index())
            if i % 20 == 0:
                print("parsed", i, flush=True)
    pd.concat(signals, ignore_index=True).to_parquet(CACHE/"early_signals.parquet", compression="zstd", index=False)
    pd.concat(prices, ignore_index=True).to_parquet(CACHE/"early_execution.parquet", compression="zstd", index=False)


if __name__ == "__main__":
    main()

"""Latency and same-side participation check on an immutable sample of simulated orders."""
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from net_alpha_data import BASE, CACHE, RESULTS
from net_alpha_engine import account, book_weights, market, panels, spread_frame
from recovery_events import digest
from recovery_tape import LIMIT

DIR = CACHE/"tape"
ORDERS = RESULTS/"tape_orders.csv"


def sample():
    # Quotes for position sizes. Do not consult net performance when sampling.
    signals, prices = panels(True)
    rows = []
    for y in [2025, 2026]:
        m, f = market(signals, prices, "legacy", y)
        score = f.flow7.where(f.groupby("day").logliq.rank(pct=True) > 1/3)
        weights = book_weights(spread_frame(m, f, score))
        _, detail = account(m, weights, detail=True)
        quantity = detail["net_order"]
        i, j = np.where(abs(quantity) > 1e-12)
        z = pd.DataFrame({"day":m.days[i], "symbol":np.array(m.symbols)[j], "size":quantity[i,j],
                          "open":m.price[i,j], "vol":m.sigma[i,j], "hourly":m.hourly[i,j]})
        z["date"] = z.day.dt.strftime("%Y-%m-%d")
        z["side"] = np.sign(z["size"]).astype(int)
        z["key"] = [hashlib.sha256(f"flow-v1:{d}:{s}".encode()).hexdigest() for d, s in zip(z.date,z.symbol)]
        z["draw"] = -np.log(z.key.map(lambda k:(int(k[:12],16)+.5)/2**48))/z["size"].abs()
        z["month"] = z.date.str[:7]
        selected = z.sort_values("draw").groupby(["month","side"]).head(5)
        rows.append(selected)
    return pd.concat(rows).sort_values(["day","symbol"]).drop(columns="day")


def fill(trades, side, usd, delay):
    window = trades.loc[trades.ms.between(delay*1000, (delay+10)*1000, inclusive="left")
                        & trades.is_buyer_maker.eq(side < 0)]
    affordable = (window.price*window.quantity*.1).to_numpy(float)
    executed = np.minimum(affordable, np.maximum(0, usd - (np.cumsum(affordable)-affordable)))
    filled = executed.sum()
    px = filled/(executed/window.price.to_numpy()).sum() if filled > 0 else None
    return min(float(filled/usd), 1.), px


def archive(session, row):
    name = f"{row.symbol}-aggTrades-{row.date}.zip"
    url = BASE.replace("/monthly", "/daily")+f"/aggTrades/{row.symbol}/{name}"
    head = session.head(url, timeout=(6, 20))
    if head.status_code == 404:
        return {"reason":"absent"}
    head.raise_for_status()
    size = int(head.headers.get("Content-Length", 0))
    if not 0 < size <= LIMIT:
        return dict(reason="size_cap", file_bytes=size)
    side = session.get(url+".CHECKSUM", timeout=(6, 20))
    side.raise_for_status()
    sha, listed = side.text.split()
    result = session.get(url, timeout=(8, 75))
    result.raise_for_status()
    if len(result.content) != size or hashlib.sha256(result.content).hexdigest() != sha or listed.lstrip("*") != name:
        raise ValueError(f"Source mismatch: {name}")
    start = pd.Timestamp(row.date, tz="UTC").value//10**6+3600000
    chunks = []
    with zipfile.ZipFile(io.BytesIO(result.content)) as z:
        if z.namelist() != [name[:-3]+"csv"]:
            raise ValueError(name)
        with z.open(z.namelist()[0]) as stream:
            for raw in pd.read_csv(stream, usecols=["agg_trade_id","transact_time","price","quantity","is_buyer_maker"],
                                   chunksize=30000):
                ms = raw.transact_time-start
                if (ms >= 0).any():
                    chunks.append(raw.assign(ms=ms).loc[ms.between(0, 40000, inclusive="left")])
                if ms.max() >= 40000:
                    break
    record = dict(sha=sha, file_bytes=size)
    if not chunks:
        return dict(**record, reason="no_trades")
    tape = pd.concat(chunks)
    if (tape.empty or not tape.transact_time.is_monotonic_increasing or
            not tape.agg_trade_id.diff().dropna().eq(1).all() or not (tape[["price","quantity"]] > 0).all().all()
            or not tape.is_buyer_maker.isin([True,False]).all()):
        return dict(**record, reason="unresolved")
    if not np.isclose(tape.price.iloc[0], row.open, rtol=1e-7, atol=1e-12):
        return dict(**record, reason="open_difference")
    for capital in (10000,100000):
        usd = abs(row.size)*capital
        if pd.notna(row.vol) and pd.notna(row.hourly):
            record[f"assumed_{capital}"] = 5+10000*row.vol*np.sqrt(usd/row.hourly)
        for delay in (1, 5, 30):
            ratio, price = fill(tape, row.side, usd, delay)
            record[f"ratio_{capital}_{delay}"] = ratio
            if price is not None:
                record[f"drift_{capital}_{delay}"] = row.side*(price/row.open-1)*1e4
    return dict(**record, reason="ok")


def main():
    DIR.mkdir(exist_ok=True)
    if not ORDERS.exists():
        sample().to_csv(ORDERS, index=False)
    orders = pd.read_csv(ORDERS)
    code = digest(Path(__file__))
    session = requests.Session()
    results = []
    for i, row in enumerate(orders.itertuples(), 1):
        record = DIR/f"{row.key}.json"
        if not record.exists():
            for k in range(4):
                try:
                    res = archive(session, row)
                    break
                except requests.RequestException:
                    if k == 3:
                        raise
                    time.sleep(2**k)
            record.write_text(json.dumps(dict(key=row.key, program=code, **res), allow_nan=False))
        results.append(json.loads(record.read_text()))
        if i % 20 == 0:
            print(i, len(orders), flush=True)
    table = orders.merge(pd.DataFrame(results), on="key", validate="1:1")
    table.to_csv(RESULTS/"tape_fills.csv", index=False)
    rows = []
    for capital in [10000,100000]:
        for delay in [1,5,30]:
            for label, t in [("all",table), *table.groupby("side")]:
                ratio = t[f"ratio_{capital}_{delay}"]
                filled = t[ratio >= 1-1e-8]
                drift = filled[f"drift_{capital}_{delay}"]
                rows.append(dict(capital=capital, delay=delay, side=label, requested=len(t),
                                 observed=ratio.count(), complete=len(filled), mean=drift.mean(),
                                 median=drift.median(), p90=drift.quantile(.9), p95=drift.quantile(.95),
                                 p99=drift.quantile(.99), modeled=filled[f"assumed_{capital}"].mean(),
                                 above=(drift > filled[f"assumed_{capital}"]).mean()))
    pd.DataFrame(rows).to_csv(RESULTS/"tape_summary.csv", index=False)
    print(table.reason.value_counts())


if __name__ == "__main__":
    main()

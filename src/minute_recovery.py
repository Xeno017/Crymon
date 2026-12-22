"""Single-asset USDT futures replay, with distinct signal, confirmation and execution clocks."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from recovery_events import OUT, digest
from recovery_source import MINUTE, read_month

M = pd.Timedelta(minutes=1)
CACHE = OUT / "minute"


def five_minutes(bars):
    if (bars.index[0].minute % 5 or len(bars) % 5 or
            not bars.index.equals(pd.date_range(bars.index[0], periods=len(bars), freq="min"))):
        raise ValueError("Require aligned five-minute groups on a dense grid")
    def matrix(col):
        return bars[col].to_numpy().reshape(-1, 5)
    prices = matrix("close")
    candles = pd.DataFrame({
        "o": matrix("open")[:, 0], "h": matrix("high").max(axis=1),
        "l": matrix("low").min(axis=1), "c": prices[:, -1],
        "turn": matrix("quote_volume").sum(axis=1),
        "buy": matrix("taker_buy_quote_volume").sum(axis=1),
        "trades": matrix("count").sum(axis=1), "mark": matrix("mc")[:, -1],
    }, index=bars.index[::5]+5*M)
    candles.loc[~np.isfinite(prices).all(axis=1)] = np.nan
    return candles


def candidates(c):
    floor = c.l.shift().rolling(24).min()
    top = c.h.shift().rolling(24).max()
    drift = (c.c.shift()/c.o.shift(24)-1).abs()
    width = top/floor-1
    body = np.log(c.o/c.c)
    rms = np.sqrt(body.shift().pow(2).rolling(24).mean())
    depth = np.log(floor/c.c)
    valid = (c.o.between(floor, top) & (body >= .005) & (depth >= .001) & rms.notna())
    calm = (width <= .008) & (drift <= .0025) & (body >= 4*rms)
    ordinary = (width >= .012) | (drift >= .004)
    x = pd.DataFrame(dict(arm=np.where(calm, "calm", "ordinary"), loss=body, depth=depth,
                          rms=rms, width=width, drift=drift, floor=floor, close=c.c,
                          shock_range=np.log(c.h/c.l), quote=c.turn, sell=1-c.buy/c.turn,
                          burst=c.turn/c.turn.shift().rolling(24).mean(),
                          pre_volume=c.turn.shift().rolling(24).sum()))
    return x.loc[valid & (calm | ordinary)]


def confirm(x, candles):
    r = candles.reindex(x.index + 5*M).set_axis(x.index)
    out = x.copy()
    out["confirmed"] = r.c.notna()
    out["retracement"] = np.log(r.c/x.close)
    out["post_range"] = np.log(r.h/r.l)
    out["post_sell"] = 1 - r.buy/r.turn
    out["post_quote"] = r.turn
    out["post_trades"] = r.trades
    out["basis"] = np.log(r.c/r.mark)
    tags = {"reclaimed": r.c >= x.floor,
            "seller_exhaustion": (x.sell > .5) & (out.post_sell <= .5),
            "resilient": (r.c > r.o) & (out.post_sell > .5),
            "range_decay": out.post_range <= .5*x.shock_range,
            "discount": out.basis <= -.0005}
    for name, mask in tags.items():
        out[name] = mask.astype(float).where(out.confirmed)
    out["discount"] = out.discount.where(out.basis.notna())
    return out


def label(b, times, lag):
    entry = times + lag*M
    end = entry + 30*M
    px = b.open.reindex(entry).to_numpy()
    exit_px = b.open.reindex(end).to_numpy()
    lows = b.low.rolling(30).min().reindex(end-M).to_numpy()
    cash = b.cash.rolling(30).sum().reindex(end-M).to_numpy()
    status = np.select([~np.isfinite(px), ~np.isfinite(exit_px), ~np.isfinite(lows),
                        ~np.isfinite(cash)], ["no_entry", "no_exit", "gap", "funding_missing"],
                       default="complete")
    ret = np.where(np.isfinite(lows), exit_px/px - 1, np.nan)
    result = pd.DataFrame(dict(status=status, entry=px, exit=exit_px, ret=ret,
                               mae=np.minimum(lows, exit_px)/px-1, funding=cash/px,
                               boundary=(entry.minute == 0) | (end.minute == 0)), index=times)
    return result.add_suffix("_" + str(lag))


def replay(b, start, end, last=None):
    c = five_minutes(b)
    x = candidates(c)
    keep = []
    for t in x.index[(x.index > start) & (x.index <= end)]:
        if last is None or t-last >= 70*M:
            keep.append(t)
            last = t
    events = confirm(x.loc[x.index.isin(keep)], c)
    rows = [events] + [label(b, events.index, lag) for lag in (1, 6, 11)]
    return pd.concat(rows, axis=1).rename_axis("detected"), last


def build(symbol, months, offline):
    directory = CACHE / symbol
    directory.mkdir(parents=True, exist_ok=True)
    previous = None
    last = None
    prior_sha = ""
    pending = None
    for i, month in enumerate(months):
        file = directory / f"{month}.parquet"
        record = directory / f"{month}.json"
        if file.exists() and record.exists():
            meta = json.loads(record.read_text())
            if (meta.get("code") == version() and meta["ledger"] == digest(file)
                    and meta.get("parent") == prior_sha):
                last = pd.Timestamp(meta["last"]) if meta["last"] else None
                prior_sha = digest(record)
                previous = None
                pending = None
                continue
        if previous is None and i:
            previous = read_month(symbol, months[i-1], offline)[0].tail(180)
        current, evidence = pending if pending is not None else read_month(symbol, month, offline)
        following, next_sha = None, None
        if i+1 < len(months):
            following, next_sha = read_month(symbol, months[i+1], offline)
            pending = following, next_sha
        frame = pd.concat([z for z in [previous, current, None if following is None else
                                       following.head(45)] if z is not None])
        events, last = replay(frame, current.index[0], current.index[-1]+M, last)
        events.reset_index().assign(symbol=symbol).to_parquet(file, index=False, compression="zstd")
        meta = dict(**evidence, following=next_sha, last=last.isoformat() if last else None,
                    code=version(), ledger=digest(file), parent=prior_sha, events=len(events))
        record.write_text(json.dumps(meta, indent=2))
        prior_sha = digest(record)
        previous = current.tail(180).copy()
        if (i+1) % 6 == 0 or i+1 == len(months):
            print(symbol, month, flush=True)


def version():
    return [digest(MINUTE), digest(Path(__file__)), digest(Path(__file__).with_name("recovery_source.py"))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    config = json.loads(MINUTE.read_text())
    months = pd.period_range(config["start"], config["end"], freq="M").astype(str).tolist()
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(build, symbol, months, args.offline) for symbol in config["symbols"]]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()

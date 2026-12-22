"""Out-of-name annual selection using only the previous December. Never backfill members."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from minute_recovery import M, replay, version
from recovery_events import OUT, PLAN, RESULTS, ROOT, digest, inventory
from recovery_screen import net
from recovery_source import archive, clean, read_month

ROT = PLAN.with_name("recovery_rotation.json")
DIR = OUT / "rotation"


def select_universe(history, year, exclude):
    x = history.loc[history.month.eq(f"{year-1}-12") & ~history.symbol.isin(exclude)
                    & history.positive_quote_rows.ge(720)]
    return x.sort_values(["quote_volume_sum", "symbol"], ascending=[False, True]).head(20)


def source(symbol, month, valid):
    p = pd.Period(month, freq="M")
    grid = pd.date_range(p.start_time, (p+1).start_time, freq="min", inclusive="left", tz="UTC")
    blank = pd.DataFrame(index=grid, columns=["open", "high", "low", "close", "quote_volume",
                         "taker_buy_quote_volume", "count", "mo", "mc", "cash"], dtype=float)
    info = dict(symbol=symbol, month=month, active=0, minutes=len(grid), marked=0, schedule_ok=False)
    if month not in valid:
        return blank, dict(**info, status="no_hour_archive")
    try:
        bars, report = read_month(symbol, month)
        report["status"] = "covered" if report["schedule_ok"] else "irregular_funding"
        return bars, report
    except (requests.HTTPError, ValueError) as exc:
        if isinstance(exc, requests.HTTPError) and exc.response.status_code != 404:
            raise
        info["status"] = "partial_sources"
        info["reason"] = str(exc)[:180]
    for kind in ["klines", "markPriceKlines"]:
        try:
            raw, sha = archive(symbol, month, kind)
            df = clean(raw, grid, mark=kind != "klines")
            blank[df.columns] = df
            info[kind] = sha
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
    info.update(active=int(blank.close.count()), marked=int(blank.mo.count()))
    return blank, info


def describe_path(events, b):
    t = events.index
    prior = np.log(b.close / b.mc).rolling(120, min_periods=110).median()
    events["prior_basis"] = prior.reindex(t-6*M).to_numpy()
    for lag in (6, 11):
        enter = b.mo.reindex(t+lag*M).to_numpy()
        exit_px = b.mo.reindex(t+(lag+30)*M).to_numpy()
        events[f"entry_basis_{lag}"] = np.log(events[f"entry_{lag}"]/enter)
        events[f"mark_return_{lag}"] = exit_px/enter - 1
    return events


def run_year(symbol, year, end, months):
    prefix = DIR / f"{symbol}-{year}"
    side = prefix.with_suffix(".json")
    output = prefix.with_suffix(".parquet")
    key = version() + [digest(ROT), digest(Path(__file__)), sorted(months)]
    if side.exists() and output.exists():
        record = json.loads(side.read_text())
        if record["code"] == key and record["hash"] == digest(output):
            return record["sources"]
    span = pd.period_range(f"{year}-01", min(end, f"{year}-12"), freq="M").astype(str).tolist()
    last, previous = None, None
    frames, records = [], []
    pending = source(symbol, span[0], months)
    for i, month in enumerate(span):
        current, meta = pending
        records.append(meta)
        pending = source(symbol, span[i+1], months) if i+1 < len(span) else (None, None)
        nxt = pending[0]
        full = pd.concat([a for a in (previous, current, None if nxt is None else nxt.head(45))
                          if a is not None])
        x, last = replay(full, current.index[0], current.index[-1]+M, last)
        x = x[x.index >= pd.Timestamp(f"{year}-01-01", tz="UTC")+195*M]
        if len(x):
            frames.append(describe_path(x, full))
        previous = current.tail(180).copy()
    if frames:
        data = pd.concat(frames).reset_index().assign(symbol=symbol, year=year)
    else:
        data = pd.DataFrame(columns=["detected", "symbol", "year"])
    data.to_parquet(output, compression="zstd", index=False)
    side.write_text(json.dumps(dict(sources=records, hash=digest(output), code=key)))
    print(year, symbol, len(data), flush=True)
    return records


def load():
    plan = json.loads(ROT.read_text())
    months = json.loads(PLAN.read_text())["source"]
    history = inventory(months)
    exclude = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    selected = pd.concat([select_universe(history, year, exclude).assign(year=year)
                          for year in plan["years"]])
    return plan, history, selected


def main():
    plan, history, selected = load()
    DIR.mkdir(exist_ok=True, parents=True)
    selected[["year", "symbol", "month", "positive_quote_rows", "quote_volume_sum", "sha256"]].to_csv(
        RESULTS / "rotation_names.csv", index=False)
    sources, frames, errors = [], [], []
    with ThreadPoolExecutor(3) as pool:
        jobs = [(row.symbol, row.year, pool.submit(run_year, row.symbol, row.year, plan["end"],
                 set(history.loc[history.symbol == row.symbol, "month"]))) for row in selected.itertuples()]
        for symbol, year, job in jobs:
            try:
                sources.extend(job.result())
                f = pd.read_parquet(DIR / f"{symbol}-{year}.parquet")
                if not f.empty:
                    frames.append(f)
            except Exception as exc:
                errors.append((symbol, year, str(exc)))
                print("Incomplete:", errors[-1], flush=True)
    if errors:
        raise RuntimeError(errors)
    pd.DataFrame(sources).to_csv(RESULTS / "rotation_sources.csv", index=False)
    x = pd.concat(frames, ignore_index=True)
    x["day"] = x.detected.dt.floor("D")
    for lag in (6, 11):
        for fee in (10, 30):
            x[f"pnl{fee}_{lag}"] = (net(x[f"ret_{lag}"], fee) -
                                   x[f"funding_{lag}"]).where(x[f"status_{lag}"] == "complete")
    x["net10"], x["net30"] = x.pnl10_6, x.pnl30_6
    x["hit"] = (x.net10 > 0).astype(float).where(x.net10.notna())
    x["tail"] = (x.mae_6 <= -.01).astype(float).where(x.net10.notna())
    x.to_parquet(OUT / "rotation.parquet", compression="zstd", index=False)
    print(x.status_6.value_counts())


if __name__ == "__main__":
    main()

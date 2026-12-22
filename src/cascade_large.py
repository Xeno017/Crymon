"""Monthly historical cap ranks, independent of Binance quote volume."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from cascade_history import CACHE, STORE, one
from cascade_test import BEGIN, OUT, STOP, execute, reference, rules, select, summary
from net_alpha_pairs import interval

DEST = OUT / "large"
STABLE = {"USDT", "USDC", "DAI", "BUSD", "USDE", "USDS", "USD1", "USDD", "FDUSD", "TUSD", "USDF"}
ALIASES = {"SHIB": "1000SHIB", "PEPE": "1000PEPE"}


def roster(ranks, eligible):
    ranks = ranks.sort_values(["month", "rank"]).copy()
    code = ranks.ticker.str.upper()
    ranks["symbol"] = code.replace(ALIASES) + "USDT"
    ranks["stable"] = code.isin(STABLE)
    ranks["usable"] = ranks.symbol.isin(eligible) & ~ranks.stable
    ranks["literal"] = (ranks["rank"] <= 10) & ranks.usable
    ranks["ten"] = ranks.usable & (ranks.usable.cumsum() <= 10)
    return ranks


def prepare():
    x = pd.read_parquet(CACHE / "signals.parquet")
    x = x[x.eligible]
    raw = pd.read_csv(DEST / "ranks.csv")
    days = {s: g.day for s, g in x.groupby("symbol")}
    tables, jobs = [], []
    for start in pd.date_range("2023-04-01", "2026-11-01", freq="MS", tz="UTC"):
        r = raw[raw.month == start.strftime("%Y-%m")]
        if len(r) < 10 or pd.to_datetime(r.snapshot.astype(str), utc=True).max() >= start:
            raise ValueError(str(start))
        table = roster(r, x[x.day.eq(start)].symbol)
        if not x.day.eq(start).any():
            continue
        if table.ten.sum() != 10:
            raise ValueError(table)
        tables.append(table)
        jobs.extend((s, start, days[s]) for s in table.loc[table.ten, "symbol"])
    panel = pd.concat(tables)
    panel.to_csv(DEST / "roster.csv", index=False)
    STORE.mkdir(exist_ok=True, parents=True)
    print(
        "new months",
        sum(not (STORE / f"{d:%Y-%m}_{s}.parquet").exists() for s, d, _ in jobs),
        flush=True,
    )
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(DEST / "sources.csv", index=False)
    if not manifest.status.eq("ok").all():
        raise RuntimeError(manifest[manifest.status != "ok"])
    return panel


def run():
    panel = prepare()
    ref = reference().loc[BEGIN:STOP]
    records, ledger = [], []
    for label in ["ten", "literal"]:
        members = panel[panel[label]]
        x = pd.concat(
            [
                pd.read_parquet(STORE / f"{r.month}_{r.symbol}.parquet")
                for r in members.itertuples()
            ],
            ignore_index=True,
        )
        x = x[x.t.between(BEGIN + pd.Timedelta(hours=1), STOP + pd.Timedelta(hours=22, minutes=49))]
        shock = (x.ret.abs() >= 0.05) & (x.ret.abs() >= 4 * x.sigma) & (x.ratio >= 4)
        for lag in (6, 8):
            parts = []
            for name, hit in [("dip", x.ret < 0), ("upside_follow", x.ret > 0)]:
                y = select(x, (shock & hit).astype(float)).assign(budget=50.0)
                parts.append(execute(y, lag, 60).assign(leg=name))
            z = pd.concat(parts).sort_values("t")
            ledger.append(z.assign(pool=label, delay=lag - 5, model="candidate"))
            for k, g in [("all", ref), *ref.groupby(ref.index.year)]:
                a = z[z.day.isin(g.index)]
                pnl = a.groupby("day").net.sum() / 10000
                lo, hi = interval(pnl.reindex(g.index, fill_value=0.0).to_numpy(), 14)
                eq = np.r_[0.0, a.groupby("t").net.sum().cumsum() / 10000]
                records.append(
                    dict(
                        pool=label,
                        delay=lag - 5,
                        model="candidate",
                        period=k,
                        exit_dd=(eq - np.maximum.accumulate(eq)).min(),
                        lo=lo,
                        hi=hi,
                        active_pressure=pnl.corr(g.persistent),
                        active_trend=pnl.corr(g.trend28),
                        dip=a[a.leg == "dip"].net.sum() / 10000,
                        chase=a[a.leg == "upside_follow"].net.sum() / 10000,
                        joint=(a.net + a.paid - 0.001 * a.turnover).sum() / 10000,
                        **summary(a, g),
                    )
                )
        snap = pd.read_parquet(OUT / "events.parquet")
        monthly = members[["symbol", "month"]]
        snap = snap.assign(month=snap.t.dt.strftime("%Y-%m")).merge(monthly, on=["symbol", "month"])
        snap = snap[snap.t.between("2026-07-13 01:00", "2026-08-06 22:49")].reset_index(drop=True)
        g = ref.loc["2026-07-13":"2026-08-06"]
        for name in ["cascade", "long_flush", "short_flush"]:
            y = select(snap, rules(snap, True)[name])
            for h in [15, 60]:
                a = execute(y, 6, h)
                records.append(
                    dict(
                        pool=label, delay=1, model=name, hold=h, period="snapshot", **summary(a, g)
                    )
                )
                ledger.append(a.assign(pool=label, delay=1, model=name, hold=h))
    pd.DataFrame(records).to_csv(DEST / "summary.csv", index=False)
    pd.concat(ledger).to_csv(
        DEST / "fills.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()

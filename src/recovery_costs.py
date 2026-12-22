"""Revalue the previously selected hourly rank basket with settlement and gap sensitivity."""
import csv
import io
import sqlite3
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd

from recovery_events import OUT, RESULTS
from recovery_screen import block_draws
from recovery_settlements import DB, check, months

HOUR = 3_600_000


@lru_cache(maxsize=64)
def span(m):
    a = pd.Period(m, freq="M")
    return a.start_time.value//10**6//HOUR, (a+1).start_time.value//10**6//HOUR


def settlement_grid(hours, interval, rates, start, end, local):
    if (len(hours) == 0 or hours[0] < start or hours[-1] >= end or (np.diff(hours) <= 0).any()
            or not np.isin(interval, [1, 2, 4, 8]).all() or not np.isfinite(rates).all()):
        return None
    gaps = np.diff(hours) != interval[1:]
    if not local and (hours[0] != start or hours[-1]+interval[-1] != end or gaps.any()):
        return None
    p = np.full(end-start, np.nan)
    stop = end if hours[-1]+interval[-1] == end else hours[-1]+1
    p[hours[0]-start:stop-start] = 0.
    for k in np.flatnonzero(gaps):
        p[hours[k]-start+1:hours[k+1]-start] = np.nan
    p[hours-start] = rates
    return p


def decode(s, m, sha, payload, local=False):
    if sha == "unavailable":
        return None
    check(payload, sha, f"{s}-fundingRate-{m}.zip")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        rows = list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())))
    if not rows:
        return None
    ts = np.array([int(row["calc_time"]) for row in rows])
    hours = ts//HOUR
    interval = np.array([int(row["funding_interval_hours"]) for row in rows])
    rates = np.array([float(row["last_funding_rate"]) for row in rows])
    start, end = span(m)
    if (ts % HOUR >= 60000).any():
        return None
    return settlement_grid(hours, interval, rates, start, end, local)


def funding(x, prefix):
    with sqlite3.connect(DB) as db:
        cache = {(s, m): (sha, blob) for s, m, sha, blob in db.execute("select * from files")}
    needed = months(x)
    pending = set(needed)-cache.keys()
    if pending:
        raise ValueError(f"Rerun recovery_settlements.py for {len(pending)} missing downloads")
    ledger, arrays = [], {}
    for s, m in needed:
        sha, payload = cache[s, m]
        p = decode(s, m, sha, payload, local=prefix.endswith("_window"))
        if p is not None:
            arrays[s, m] = p
        ledger.append(dict(symbol=s, month=m, sha256=sha, regular=p is not None and np.isfinite(p).all()))
    pd.DataFrame(ledger).to_csv(RESULTS / f"{prefix}_sources.csv.gz", index=False,
                                compression={"method": "gzip", "mtime": 0})
    path = x[[f"h{i}" for i in range(25)]].to_numpy()
    flow = np.full(path.shape, np.nan)
    for i, (s, start) in enumerate(zip(x.symbol, x.start)):
        hour = start.value//10**6//HOUR
        m = start.strftime("%Y-%m")
        a, b = span(m)
        k = min(25, b-hour)
        if (s, m) in arrays:
            flow[i, :k] = arrays[s, m][hour-a:hour-a+k]
        if k < 25:
            nxt = (s, (start+pd.Timedelta(hours=24)).strftime("%Y-%m"))
            if nxt in arrays:
                flow[i, k:] = arrays[nxt][:25-k]
    amounts = flow * path/path[:, :1]
    return amounts[:, :-1].sum(axis=1), amounts[:, 1:].sum(axis=1)


def fill_account(x, prefix="peer"):
    x = x.copy()
    x["cash"], x["late_cash"] = funding(x, prefix)
    x["signed"] = x.side*x.ret_24
    x["price_net"] = x.signed - .001*(2+x.ret_24)
    x["charge"] = x.cash*x.side
    x["net10"] = x.price_net - x.charge
    x["net30"] = x.net10 - .002*(2+x.ret_24)
    x["alternate"] = x.price_net - x.late_cash*x.side
    x["worst_case"] = x.net10.fillna(-1.)
    # $10k gross per clock. Participation vs trailing mean, not traded depth.
    x["participation"] = 10000 / (2*(x.n//5)) / x.prior_mean
    cols = ["start", "symbol", "side", "n", "ret_24", "cash", "late_cash", "net10", "participation"]
    x[cols].to_csv(RESULTS / f"{prefix}_legs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    groups = x.groupby("decision")
    fields = ["signed", "price_net", "charge", "net10", "net30", "alternate", "worst_case"]
    sizes = groups.size()
    if (groups.side.sum() != 0).any() or (sizes != 2*(groups.n.first()//5)).any():
        raise ValueError("Missing side or constituent")
    clocks = groups[fields].mean().where(groups[fields].count().eq(sizes, axis=0))
    clocks["long"] = x[x.side == 1].groupby("decision").net10.mean()
    clocks["short"] = x[x.side == -1].groupby("decision").net10.mean()
    clocks["cap"] = groups.participation.max()
    clocks["legs"] = sizes
    clocks["missing_ret"] = sizes - groups.ret_24.count()
    clocks["missing_all"] = sizes - groups.net10.count()
    for c in ["long", "short"]:
        clocks[c] = clocks[c].where(clocks.net10.notna())
    return clocks


def stats(z):
    g = z.dropna(subset=["net10"])
    y = g.net10
    day = g.index.floor("D")
    daily = y.groupby(day).sum()
    boot = block_draws(day, np.column_stack([y, np.ones(len(g))]), draws=10000)
    lo, hi = np.quantile(boot[:, 0]/boot[:, 1], [.025, .975])
    common = g.dropna(subset=["alternate"])
    return dict(clocks=len(z), complete=len(g), legs=z.legs.sum(), no_price=z.missing_ret.sum(),
                no_pnl=z.missing_all.sum(), gross=g.signed.mean(), price=g.price_net.mean(),
                funding_cost=g.charge.mean(), net10=y.mean(), lo=lo, hi=hi, median=y.median(),
                net30=g.net30.mean(), long10=g.long.mean(), short10=g.short.mean(),
                break_even_bp=10*y.mean()/(g.signed.mean()-g.price_net.mean())+10,
                paired=len(common), paired_net=common.net10.mean(), alternate=common.alternate.mean(),
                no_best3=y[~day.isin(daily.nlargest(3).index)].mean(), stressed=z.worst_case.mean(),
                cap_fail=(g.cap > .01).sum(), capped=y[g.cap <= .01].mean())


def main(prefix="peer"):
    x = pd.read_parquet(OUT / f"{prefix.removesuffix('_window')}_orders.parquet")
    clocks = fill_account(x, prefix)
    clocks.to_csv(RESULTS / f"{prefix}_pnl.csv", index=True)
    out = [dict(period=period, **stats(g)) for period, g in
           [*clocks.groupby(clocks.index.year), ("later", clocks)]]
    ds = pd.DataFrame(out)
    ds.to_csv(RESULTS / f"{prefix}_costs.csv", index=False)
    print(ds.set_index("period").T.round(6).to_string())


if __name__ == "__main__":
    main()
    main("peer_window")

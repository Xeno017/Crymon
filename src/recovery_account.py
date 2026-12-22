"""Bounded overlapping paper tranches. Missing paths remain reserved and stress-priced."""
import json

import numpy as np
import pandas as pd

from recovery_events import PLAN, RESULTS
from recovery_screen import read_events

CFG = json.loads(PLAN.with_name("recovery_account.json").read_text())


def allocate(x):
    x = x.copy()
    capital = CFG["capital"]
    g = x.groupby("start")
    counts = g.side.transform("size")
    if (g.side.sum() != 0).any() or (counts != 2*(x.n//5)).any() or (x.turnover <= 0).any():
        raise ValueError("Invalid basket")
    desired = capital / CFG["sleeves"] / counts
    sizes = g.turnover.transform("min") / 24 * CFG["prior_hour_fraction"]
    x["usd"] = np.minimum(desired, sizes)
    if x.usd.isna().any() or x.duplicated(["symbol", "start"]).any():
        raise ValueError("Unusable order inputs")
    x["end"] = x.start + pd.Timedelta(hours=24)
    if x.sort_values("start").groupby("symbol").start.diff().lt(pd.Timedelta(hours=24)).any():
        raise ValueError("Overlapping position in same contract")
    reservations = x.groupby("start").usd.sum()
    peaks = reservations.rolling("24h", closed="right").sum()
    if peaks.max() > capital + 1e-8:
        raise ValueError("Capacity exceeded")
    return x, peaks.max()/capital


def run(prefix, features):
    legs = pd.read_csv(RESULTS / f"{prefix}_window_legs.csv.gz", parse_dates=["start"])
    z = legs.merge(features, how="left", validate="1:1", on=["symbol", "start"])
    if z.turnover.isna().any():
        raise ValueError("Mismatch between decision and order")
    x, peak = allocate(z)
    x["day"] = x.end.dt.floor("D")
    end = max(pd.Timestamp("2026-11-30", tz="UTC"), x.day.max())
    dates = pd.date_range(pd.Timestamp("2025-01-01", tz="UTC"), end, freq="D")
    capital = CFG["capital"]
    records, daily = [], []
    unknown = x.net10.isna()
    for fee in (10, 30):
        observed = (x.net10 - (fee-10)/1e4*(2+x.ret_24))*x.usd
        for loss in CFG["unknown_leg_net"]:
            y = observed.where(~unknown, loss*x.usd)
            by_day = pd.DataFrame(dict(day=x.day, pnl=y, gross=x.usd,
                                        missing=x.usd.where(unknown, 0))).groupby("day").sum()
            by_day = by_day.reindex(dates, fill_value=0)
            path = np.r_[0., by_day.pnl.cumsum().to_numpy()]/capital
            key = dict(model=prefix, fee=fee, missing_return=loss)
            records.append(dict(**key, trades=len(x), decisions=x.start.nunique(), gross=x.usd.sum(),
                                unknown=int(unknown.sum()), missing_usd=x.usd[unknown].sum(),
                                censored=int((x.end >= "2026-12-01").sum()),
                                no_price=int(x.ret_24.isna().sum()), peak_gross=peak,
                                rebalance_free_pnl=y.sum(), return_on_initial=path[-1],
                                worst_day=by_day.pnl.min()/capital,
                                drawdown_initial=(path-np.maximum.accumulate(path)).min(),
                                missing_break_even=-observed.sum()/x.usd[unknown].sum()))
            daily.append(by_day.rename_axis("day").reset_index().assign(**key))
    return records, daily


def main():
    signals = read_events()[["symbol", "decision", "turnover"]].copy()
    signals["start"] = signals.decision+pd.Timedelta(hours=1)
    rows, ledger = [], []
    for name in ("peer", "plain"):
        records, daily = run(name, signals)
        rows.extend(records)
        ledger.extend(daily)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "account.csv", index=False)
    pd.concat(ledger).to_csv(RESULTS / "account_daily.csv.gz", index=False,
                             compression={"method": "gzip", "mtime": 0})
    print(table[["model", "fee", "missing_return", "missing_usd", "peak_gross",
                 "return_on_initial", "drawdown_initial", "missing_break_even"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

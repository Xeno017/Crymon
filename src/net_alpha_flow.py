"""Predeclared order-flow refinements. Only lagged realized settlements can veto a position."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from net_alpha_data import CACHE, RESULTS
from net_alpha_engine import account, book_weights, market, panels, spread_frame, summarize
from net_alpha_screen import intervals, rank_ic
from recovery_events import ROOT, digest

DESIGN = ROOT / "config/net_alpha_orderflow.json"


def extend(signals, prices):
    x = signals.sort_values(["symbol", "day"]).copy()
    def rolling(f, col, n):
        return f.groupby("symbol")[col].rolling(n, min_periods=n).mean().reset_index(level=0, drop=True)
    x["persistent"] = rolling(x, "flow1", 14)
    x["fresh"] = rolling(x, "flow1", 3)-x.persistent
    # Every active asset has continuous trailing 28d features, so no silent gap bridging.
    d = prices[prices.lag.eq(1)][["symbol", "day", "rate"]].sort_values(["symbol", "day"]).copy()
    d["carry3"] = 3*rolling(d, "rate", 3)
    ok = d.groupby("symbol").day.diff(2) == pd.Timedelta(days=2)
    d.loc[~ok, "carry3"] = np.nan
    d["day"] = d.day+pd.Timedelta(days=2)
    return x.merge(d[["symbol", "day", "carry3"]], on=["symbol", "day"], how="left", validate="1:1")


def residualize(ranks):
    out = pd.Series(np.nan, index=ranks.index)
    for _, z in ranks.dropna().groupby("day"):
        if len(z) < 25:
            continue
        y = z.flow7.to_numpy()
        controls = np.column_stack([np.ones(len(z)), z[["r7", "beta", "logliq", "vol14", "r28"]]])
        out.loc[z.index] = y-controls @ np.linalg.lstsq(controls, y, rcond=None)[0]
    return out


def veto(weights, carry):
    allowed = np.isfinite(carry) & (np.sign(weights)*carry <= .0015)
    w = np.where(allowed, weights, 0.)
    buy, sell = w.clip(min=0), -w.clip(max=0)
    a, b = buy.sum(axis=1, keepdims=True), sell.sum(axis=1, keepdims=True)
    budget = np.minimum(a, b)
    return budget*(buy/np.maximum(a, 1e-10) - sell/np.maximum(b, 1e-10))


def build(m, f):
    cols = ["flow7", "r7", "beta", "logliq", "vol14", "r28", "persistent", "fresh", "asym", "change7"]
    r = f.groupby("day")[cols].rank(pct=True)
    residual = residualize(r.assign(day=f.day))
    specs = dict(persistent=r.persistent, fresh=r.fresh, pressure_reversal=r.flow7-r.change7,
                 stable_flow=residual, nonlottery=r.persistent-r.asym,
                 flow_liquid=r.flow7.where(r.logliq > 1/3), capped=r.flow7,
                 residual_cost=residual, rebound_cost=r.flow7-r.change7)
    carry = spread_frame(m, f, f.carry3)
    for name, score in specs.items():
        v = spread_frame(m, f, score)
        w = book_weights(v)
        if name in ("capped", "residual_cost", "rebound_cost"):
            w = veto(w, carry)
        yield name, v, w


def run(signals, trades, cohort, year, proxy=False):
    m, f = market(signals, trades, cohort, year)
    tab, paths = [], []
    for name, v, w in build(m, f):
        day = account(m, w)
        day["ic"] = rank_ic(m, v, 7)
        key = dict(factor=name, year=year, cohort=cohort)
        tab.append(dict(**key, **summarize(day), **intervals(day, 9), ic=day.ic.mean(), ic_n=day.ic.count()))
        paths.append(day.reset_index(names="day").assign(**key))
    stats = pd.DataFrame(tab)
    if list(stats.factor) != list(json.loads(DESIGN.read_text())["candidates"]):
        raise ValueError("Candidate definitions changed")
    prefix = ("proxy_" if proxy else "")+f"flow_{cohort}_{year}"
    pd.concat(paths).to_parquet(CACHE/f"{prefix}.parquet", index=False, compression="zstd")
    stats.to_csv(RESULTS/f"{prefix}.csv", index=False)
    print(prefix, flush=True)
    print(stats[["factor", "gross", "paid", "net", "sharpe", "stress", "ex_top3"]].round(4).to_string(index=False))
    return pd.concat(paths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--proxy", action="store_true")
    args = p.parse_args()
    prefix = ("proxy_" if args.proxy else "")+"flow"
    lock = RESULTS/f"{prefix}_selection.json"
    raw, trades = panels(args.proxy)
    signals = extend(raw, trades)
    if args.evaluate:
        if args.proxy or json.loads(lock.read_text())["script"] != digest(Path(__file__)):
            raise ValueError("Full mark archive and selection required")
        for c in ["legacy", "later"]:
            for y in [2025, 2026]:
                run(signals, trades, c, y)
        return
    d = pd.concat([run(signals, trades, "legacy", y, args.proxy) for y in [2023, 2024]])
    rows = []
    for name, g in d.groupby("factor"):
        day = g.set_index("day").sort_index()
        totals = day.groupby("year")[["net", "gross"]].sum()
        stats = summarize(day)
        ok = bool((totals > 0).all().all() and stats["stress"] > 0 and stats["ex_top3"] > 0)
        rows.append(dict(factor=name, eligible=ok, y23=totals.net.loc[2023], y24=totals.net.loc[2024],
                         **stats, **intervals(day, 9)))
    frame = pd.DataFrame(rows).sort_values(["eligible", "sharpe"], ascending=False)
    frame.to_csv(RESULTS/f"{prefix}_development.csv", index=False)
    name = frame[frame.eligible].head(1).factor.tolist()
    lock.write_text(json.dumps(dict(primary=name, train_end="2024-12-31", proxy=args.proxy,
                                    script=digest(Path(__file__)), plan=digest(DESIGN)), indent=2))
    print("Selected", name)


if __name__ == "__main__":
    main()

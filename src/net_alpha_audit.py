"""Cost and stability audit for preselected order-flow candidates. All values are returns on fixed gross."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from net_alpha_data import CACHE, RESULTS
from net_alpha_engine import account, book_weights, market, panels, spread_frame, summarize
from net_alpha_flow import extend
from net_alpha_screen import intervals, rank_ic
from recovery_events import ROOT, digest

PROTOCOL = ROOT / "config/net_alpha_audit.json"
CONFIG = json.loads(PROTOCOL.read_text())
EXPLORATORY = ["nonlottery"]
ALL_NAMES = CONFIG["candidates"]+EXPLORATORY
FAMILY = 16+9+10


def scores(f, name):
    if name == "nonlottery":
        r = f.groupby("day")[["persistent", "asym"]].rank(pct=True)
        return r.persistent-r.asym
    if name == "flow_liquid":
        return f.flow7.where(f.groupby("day").logliq.rank(pct=True) > 1/3)
    if name == "flow":
        return f.flow7
    if name == "persistent":
        return f.persistent
    if name == "pressure_reversal":
        ranks = f.groupby("day")[["flow7", "change7"]].rank(pct=True)
        return ranks.flow7-ranks.change7
    raise ValueError(name)


def portfolio(m, f, name, minimum=25):
    v = spread_frame(m, f, scores(f, name))
    return v, book_weights(v, min_names=minimum)


def source(early=False):
    if early:
        signals = pd.read_parquet(CACHE/"early_signals.parquet")
        execution = pd.read_parquet(CACHE/"early_execution.parquet")
    else:
        signals, execution = panels()
    return extend(signals, execution), execution


def sensitivity(m, w, base):
    # Recompute trading costs at changed gross capital or holding clocks.
    stresses = {"same_day_5h": None, "next_day": dict(delay=1), "three_day": dict(holding=3),
                "cash_late": dict(late=True), "path_haircut": dict(strict_gap=True),
                "double_reserve": dict(funding_reserve=60, gap_loss=.2),
                "large_account": dict(capital=100000), "severe_exit": dict(gap_loss=1)}
    for key, options in stresses.items():
        if options is not None:
            yield key, account(m, w, **options).net
    yield "no_funding_receipts_net", base.net+base.paid.clip(upper=0)
    yield "no_funding", base.net+base.paid
    yield "stress20", base.stress
    yield "stress30", base.net-.002*base.turnover


def evaluate(m, alt, rich, name):
    p, f = m
    score, w = portfolio(p, f, name)
    d, detail = account(p, w, detail=True)
    ic = rank_ic(p, score, 7)
    d["ic"] = ic
    d["width"] = np.isfinite(score).sum(axis=1)
    d["formed"] = np.abs(w).sum(axis=1) > 0
    d["all_receipts_removed"] = d.net+np.minimum(detail["paid"], 0).sum(axis=1)
    d["same_day_5h"] = account(alt, w).net
    d["thin15"] = account(p, book_weights(score, min_names=15)).net
    p2, f2 = rich
    d["liquid50"] = account(p2, portfolio(p2, f2, name)[1]).net
    for k, r in sensitivity(p, w, d):
        d[k] = r
    stats = diagnostics(d)
    symbols = pd.DataFrame(dict(symbol=p.symbols, pnl=detail["pnl"].sum(axis=0),
                                fee=detail["fee"].sum(axis=0), price=detail["price"].sum(axis=0),
                                paid=detail["paid"].sum(axis=0), slip=detail["slippage"].sum(axis=0),
                                traded=np.abs(detail["net_order"]).sum(axis=0),
                                gross_days=np.abs(detail["notional"]).sum(axis=0)))
    symbols = symbols[symbols.traded.gt(0)]
    stats.update(ex_best_name=d.net.sum()-symbols.pnl.max(), ex_top5_names=d.net.sum()-symbols.pnl.nlargest(5).sum(),
                 names=len(symbols))
    return d, stats, symbols


def diagnostics(day):
    row = summarize(day)
    row.update(intervals(day, FAMILY, draws=10000))
    row.update({f"{k}56": v for k, v in intervals(day, FAMILY, block=56, draws=10000).items()})
    cols = ["next_day", "three_day", "cash_late", "path_haircut", "double_reserve", "large_account",
            "severe_exit", "no_funding_receipts_net", "no_funding", "all_receipts_removed",
            "stress20", "stress30", "same_day_5h", "thin15", "liquid50"]
    row.update({k:day[k].sum() for k in cols})
    row.update(formed=int(day.formed.sum()), ic=day.ic.mean(), ic_n=int(day.ic.count()),
               interrupted=day.intraday_gap.sum(), break_even_additional_bp=(
                   1e4*day.net.sum()/day.turnover.sum() if day.turnover.sum() else np.nan))
    return row


def audit(early):
    signals, trades = source(early)
    cohorts = [("early", 2021), ("early", 2022)] if early else [
        ("legacy", y) for y in (2023, 2024, 2025, 2026)]+[("later", y) for y in [2025, 2026]]
    stats, ledger, symbols = [], [], []
    for c, year in cohorts:
        m = market(signals, trades, c, year)
        alt = market(signals, trades, c, year, clock=5)[0]
        rich = market(signals, trades, c, year, floor=5e7)
        for name in ALL_NAMES:
            d, row, syms = evaluate(m, alt, rich, name)
            key = dict(factor=name, cohort=c, year=year)
            stats.append(dict(**key, **row))
            ledger.append(d.reset_index(names="day").assign(**key))
            symbols.append(syms.assign(**key))
        print(c, year, "done", flush=True)
    ledgers = pd.concat(ledger, ignore_index=True)
    contributions = pd.concat(symbols, ignore_index=True)
    valid = ledgers if early else ledgers[ledgers.year >= 2025]
    for (name, c), z in valid.groupby(["factor", "cohort"]):
        a = contributions[(contributions.factor == name) & (contributions.cohort == c) &
                          (contributions.year.isin(z.year.unique()))]
        names = a.groupby("symbol").pnl.sum()
        day = z.set_index("day").sort_index()
        row = diagnostics(day)
        stats.append(dict(factor=name, cohort=c, year="pooled", **row, names=len(names),
                          ex_best_name=day.net.sum()-names.max(), ex_top5_names=day.net.sum()-names.nlargest(5).sum()))
    prefix = "early" if early else "audit"
    pd.DataFrame(stats).to_csv(RESULTS/f"{prefix}_summary.csv", index=False)
    for filename, table in [("daily", ledgers), ("names", contributions)]:
        table.to_csv(RESULTS/f"{prefix}_{filename}.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    print("Verified plan", digest(PROTOCOL), digest(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true")
    audit(parser.parse_args().early)

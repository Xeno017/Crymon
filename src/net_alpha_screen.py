"""Predeclared price and positioning screens with separate research and validation files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from net_alpha_data import CACHE, RESULTS
from net_alpha_engine import (
    account,
    book_weights,
    ingredients,
    market,
    panels,
    spread_frame,
    summarize,
)
from net_alpha_features import CFG, PLAN
from recovery_events import ROOT, digest
from recovery_screen import block_draws

OI = ROOT/"config/net_alpha_positioning.json"


def positioning(f):
    pos = pd.read_parquet(CACHE/"positioning.parquet")
    g = f.merge(pos[pos.reason.eq("ok")], on=["day", "symbol"], validate="1:1", how="left")
    g.index = f.index
    def r(a):
        return a.where(g.oi_delta.notna()).groupby(g.day).rank(pct=True)-.5
    return pd.DataFrame(dict(
        large_account_gap=r(np.log(g.top_count/g.retail)),
        size_conviction=r(np.log(g.top_size/g.top_count)),
        retail_fade=-r(np.log(g.retail)),
        oi_flush=-r(g.oi_delta),
        disagreement=r(g.disagreement),
        oi_density=-r(np.log(g.open_notional/g.volume28)),
        flush_rebound=-r(g.r1)-r(g.oi_delta),
        position_shift=r(g.shift_gap),
        capitulation=-r(g.r3)-r(g.oi_delta)+r(g.shift_gap),
        flow_tension=r(g.shift_gap)-r(g.flow1)))


def intervals(d, count, block=28, draws=6000):
    # Keep the dormant days. All portfolios share the same period endpoints.
    ret = d.net.to_numpy()
    total = ret.sum()
    boot = block_draws(d.index, ret[:, None], draws=draws, block=block)[:, 0]
    lo, hi = np.quantile(boot, [.025, .975])
    p = (1+np.sum(abs(boot-total) >= abs(total)))/(1+len(boot))
    return dict(lo=lo, hi=hi, p=p, adjusted=min(1, count*p))


def rank_ic(m, scores, h):
    future = np.full(m.shape(), np.nan)
    future[:-h] = m.price[h:]/m.price[:-h]-1.
    valid = np.isfinite(scores) & np.isfinite(future)
    def unit(x):
        rank = pd.DataFrame(np.where(valid, x, np.nan)).rank(axis=1).to_numpy()
        return np.nan_to_num(rank-(valid.sum(axis=1)[:, None]+1)/2)
    v, y = unit(scores), unit(future)
    norm = np.sqrt((v*v).sum(axis=1)*(y*y).sum(axis=1))
    ic = np.divide((v*y).sum(axis=1), norm, out=np.full(len(v), np.nan),
                   where=(norm > 0) & (valid.sum(axis=1) >= 25))
    return pd.Series(ic, index=m.days)


def run(batches, topic, proxy=False):
    signals, trades = panels(proxy)
    if topic == "technical":
        factors, getter = list(CFG["factor_signs"]), ingredients
    elif topic == "positioning":
        factors, getter = list(json.loads(OI.read_text())["hypotheses"]), positioning
    else:
        raise ValueError(topic)
    for cohort, year in batches:
        m, f = market(signals, trades, cohort, year)
        features = getter(f)
        if list(features) != factors:
            raise ValueError("Protocol changed")
        ledger, rows = [], []
        for name in factors:
            score = spread_frame(m, f, features[name])
            weights = book_weights(score)
            for h in ([7, 3] if topic == "technical" else [7]):
                d = account(m, weights, holding=h)
                d["ic"] = rank_ic(m, score, h)
                k = dict(factor=name, hold=h, cohort=cohort, year=year)
                ledger.append(d.reset_index(names="day").assign(**k))
                rows.append(dict(**k, **summarize(d), ic=d.ic.mean(), ic_n=d.ic.count(),
                                 formations=int((np.abs(weights[:-h]).sum(axis=1) > 0).sum()),
                                 **intervals(d, len(factors))))
        prefix = ("proxy_" if proxy else "") + f"{topic}_{cohort}_{year}"
        stats = pd.DataFrame(rows)
        stats.to_csv(RESULTS/f"{prefix}.csv", index=False)
        pd.concat(ledger, ignore_index=True).to_parquet(CACHE/f"{prefix}.parquet", compression="zstd", index=False)
        print(prefix, "eligible", f.symbol.nunique(), "days", len(m.days), flush=True)
        print(stats[stats.hold == 7][["factor", "ic", "net", "gross", "paid", "fee", "slip", "reserve",
                                      "sharpe", "drawdown", "stress", "lo"]].round(4).to_string(index=False),
              flush=True)


def select(topic, proxy=False):
    prefix = ("proxy_" if proxy else "")+topic
    files = [CACHE/f"{prefix}_legacy_{year}.parquet" for year in [2023, 2024]]
    d = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    candidates = []
    for name, z in d[d.hold.eq(7)].groupby("factor"):
        frame = z.set_index("day").sort_index()
        annual = frame.groupby("year").net.sum()
        # Prefer equal risk across years, penalize sub-period reversals.
        eligible = bool(annual.min() > 0 and frame.stress.sum() > 0 and frame.net.sum() > frame.net.nlargest(3).sum())
        row = dict(factor=name, eligible=eligible, y23=annual.loc[2023], y24=annual.loc[2024],
                   **summarize(frame), **intervals(frame, d.factor.nunique()))
        candidates.append(row)
    table = pd.DataFrame(candidates).sort_values(["eligible", "sharpe"], ascending=False)
    table.to_csv(RESULTS/f"{prefix}_development.csv", index=False)
    chosen = table[table.eligible].head(3).factor.tolist()
    decision = dict(topic=topic, proxy=proxy, train_through="2024-12-31", primary=chosen, rule=(
        "Up to three highest development daily Sharpe with positive net by year, stress and ex-best-three. "
        "If empty, no selection. All results remain exploratory. Report every considered factor."),
        plan=digest(PLAN if topic == "technical" else OI), script=digest(Path(__file__)),
        inputs=[digest(f) for f in files])
    (RESULTS/f"{prefix}_selection.json").write_text(json.dumps(decision, indent=2))
    print("Development selection", chosen, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proxy", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--topic", choices=["technical", "positioning"], default="technical")
    args = p.parse_args()
    if args.evaluate:
        prefix = ("proxy_" if args.proxy else "")+args.topic
        lock = json.loads((RESULTS/f"{prefix}_selection.json").read_text())
        if lock["script"] != digest(Path(__file__)) or args.proxy:
            raise RuntimeError("Use the original screen with real mark records")
        run([(c, y) for c in ("legacy", "later") for y in (2025, 2026)], args.topic)
    else:
        run([("legacy", 2023), ("legacy", 2024)], args.topic, args.proxy)
        select(args.topic, args.proxy)


if __name__ == "__main__":
    main()

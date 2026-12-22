"""Calendar-clustered, cost-aware analyses for the locked hourly event screen."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from recovery_events import OUT, PLAN, RESULTS, digest


def read_events():
    audit = json.loads((OUT / "audit.json").read_text())
    file = OUT / "hourly.parquet"
    if (audit["plan"] != digest(PLAN) or audit["ledger"] != digest(file) or
            audit["program"] != digest(Path(__file__).with_name("recovery_events.py"))):
        raise ValueError("Regenerate the ledger under this protocol")
    x = pd.read_parquet(file)
    x["year"] = x.decision.dt.year
    x["day"] = x.decision.dt.floor("D")
    x["edge"] = np.where(x.breakdown, np.where(x.calm, "calm", "other_break"), "shock_only")
    x["net10"] = net(x.ret_24, 10)
    x["net30"] = net(x.ret_24, 30)
    x["hit"] = x.net10.gt(0).astype(float).where(x.net10.notna())
    x["tail"] = x.mae.le(-.03).astype(float).where(x.mae.notna())
    return x


def net(ret, bps):
    fee = bps / 1e4
    return ret - fee * (2 + ret)


def block_draws(days, values, draws=5000, seed=212, block=14):
    """Calendar-day moving blocks. Each column is additive. Include zero-event days."""
    grid = pd.date_range(days.min(), days.max(), freq="D")
    daily = pd.DataFrame(values, index=pd.DatetimeIndex(days)).groupby(level=0).sum().reindex(
        grid, fill_value=0).to_numpy()
    n = len(grid)
    rng = np.random.default_rng(seed)
    sums = np.vstack([np.zeros(daily.shape[1]), np.tile(daily, (2, 1)).cumsum(axis=0)])
    m, r = divmod(n, block)
    out = []
    for start in range(0, draws, 250):
        idx = rng.integers(0, n, (min(250, draws-start), m+1))
        part = (sums[idx[:, :m]+block] - sums[idx[:, :m]]).sum(axis=1)
        out.append(part + sums[idx[:, -1]+r] - sums[idx[:, -1]])
    return np.vstack(out)


def contrast(frame, signal, outcome, draws=5000, block=14):
    a, y = frame[signal].to_numpy(float), frame[outcome].to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(y).all() or not np.isin(a, [0, 1]).all():
        raise ValueError("Unobservable or invalid group")
    columns = np.column_stack([a*y, a, (1-a)*y, 1-a])
    yes, no = y[a == 1], y[a == 0]
    if not len(yes) or not len(no):
        return {"yes": len(yes), "no": len(no)}
    diff = yes.mean() - no.mean()
    row = dict(yes=len(yes), no=len(no), selected=yes.mean(), control=no.mean(), delta=diff)
    if min(len(yes), len(no)) < 30 or frame.day.nunique() < 30:
        return row
    v = block_draws(frame.day, columns, draws=draws, block=block)
    v = v[(v[:, 1] > 0) & (v[:, 3] > 0)]
    if len(v) < .99 * draws:
        return row
    mean = v[:, 0]/v[:, 1]
    delta = mean - v[:, 2]/v[:, 3]
    low, high = np.quantile(delta, [.025, .975])
    # Null-centered bootstrap. Bonferroni covers 5 signals x 2 endpoints.
    p = (1 + (abs(delta - diff) >= abs(diff)).sum())/(len(delta)+1)
    return {**row, "lo": low, "hi": high, "p": p, "p10": min(1, p * 10),
            "selected_lo": np.quantile(mean, .025), "selected_hi": np.quantile(mean, .975)}


def describe(x):
    valid = x[x.status == "complete"]
    return dict(n=len(x), missing=len(x)-len(valid), days=valid.day.nunique(),
                symbols=valid.symbol.nunique(), net10_bp=valid.net10.mean()*1e4,
                net30_bp=valid.net30.mean()*1e4, median10_bp=valid.net10.median()*1e4,
                hit=valid.hit.mean(), adverse=valid["tail"].mean(),
                day_equal10_bp=valid.groupby("day").net10.mean().mean()*1e4,
                delayed10_bp=net(valid.ret_delay, 10).mean()*1e4,
                short10_bp=net(valid.ret_4, 10).mean()*1e4,
                short_observed=int(valid.ret_4.count()), delay_observed=int(valid.ret_delay.count()))


def main():
    x = read_events()
    plan = json.loads(PLAN.read_text())
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, contrasts = [], []
    for label, condition in [("calm", x.edge == "calm"), ("other_break", x.edge == "other_break"),
                             ("shock_only", x.edge == "shock_only")]:
        sub = x.loc[condition]
        for period, z in [*sub.groupby("year"), ("later", sub[sub.year >= 2025])]:
            rows.append(dict(scope=label, period=period, **describe(z)))
            for signal in plan["signals"]:
                observed = z.loc[z[signal].notna() & z.status.eq("complete")]
                for outcome in ("net10", "tail"):
                    contrasts.append(dict(scope=label, period=period, signal=signal, outcome=outcome,
                                          **contrast(observed, signal, outcome)))
    annual = pd.DataFrame(rows)
    screen = pd.DataFrame(contrasts)
    annual.to_csv(RESULTS / "annual.csv", index=False)
    screen.to_csv(RESULTS / "screen.csv", index=False)
    print(annual.round(4).to_string(index=False))
    print(screen.loc[(screen.period == "later") & (screen.scope == "calm")].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

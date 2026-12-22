"""Diversification study: fixed family, training-only selection and paired cost audit."""
import json

import numpy as np
import pandas as pd

from net_alpha_audit import portfolio, source
from net_alpha_data import RESULTS
from net_alpha_engine import account, market, spread_frame
from net_alpha_fills import capacities, simulate

OUT = RESULTS / "diversify"


def features(x):
    x = x.sort_values(["symbol", "day"]).copy()
    x["range"] = np.log(x.prev_high / x.prev_low)
    x["size"] = x.size_growth - x.activity
    x["churn"] = np.log(x.volume / x.volume28)
    x["sq"] = x.r1**2
    x["pos"] = x.r1.clip(lower=0)
    x["down"] = -x.r1.clip(upper=0)
    x["impact"] = x.range / np.sqrt(x.volume / 1e6)
    x["quiet"] = x.r1 * (x.volume < x.volume28)
    x["serial"] = x.r1 * x.groupby("symbol").r1.shift()
    z = x.groupby("symbol")
    def roll(col, stat="mean", n=21):
        obj = z[col].rolling(n)
        return getattr(obj, stat)().reset_index(level=0, drop=True)
    x["tail"] = roll("r1", "max") / np.sqrt(roll("sq"))
    x["autocov"] = roll("serial") / roll("sq")
    x["range_risk"] = roll("range", "std") / roll("range")
    x["drift"] = roll("quiet") / np.sqrt(roll("sq"))
    x["impact_trend"] = np.log(roll("impact", n=7) / roll("impact"))
    x["dispersion"] = roll("churn", "std")
    x["recovery"] = roll("pos") / roll("down").replace(0, np.nan)
    x["crowd"] = roll("size", n=7)
    x["jump"] = np.sqrt(roll("sq")) / roll("range")
    return x.replace([np.inf, -np.inf], np.nan)


def signals(f):
    r = f.groupby("day")[["tail", "autocov", "range_risk", "drift", "impact_trend",
                          "dispersion", "recovery", "crowd", "jump", "beta", "vol14",
                          "positive", "r28", "activity", "vol3", "peak", "asym",
                          "logliq", "weak", "size_growth"]].rank(pct=True) - .5
    return dict(small_jumps=-r["tail"], anti_chase=-r.autocov, stable_range=-r.range_risk,
                quiet_trend=r.drift, improving_depth=-r.impact_trend, even_volume=-r.dispersion,
                steady_gains=r.positive-r.recovery, fewer_trades=r.crowd, wick=-r.jump,
                compression=r.vol14-r.vol3, defensive=r.vol14-r.beta, upside_fade=-r.asym,
                mature_volume=r.logliq-r.activity, resilient=r.weak-r.r28,
                trade_size=r.size_growth-r.activity*.5, tail_balance=r.vol14-r.peak)


def broad(score, risk=None):
    ranks = pd.DataFrame(score).rank(axis=1, pct=True)
    a = ranks.sub(ranks.mean(axis=1), axis=0).fillna(0).to_numpy()
    if risk is not None:
        a = a / np.where(np.isfinite(risk), np.maximum(.004, risk), np.inf)
    def side(x):
        pos = np.maximum(x, 0)
        return .5 * pos / np.maximum(1e-12, pos.sum(axis=1, keepdims=True))
    weights = side(a) - side(-a)
    weights[(ranks.count(axis=1) < 25).to_numpy()] = 0
    return weights


def books(m, f, selected=None):
    score, base = portfolio(m, f, "persistent")
    other = portfolio(m, f, "nonlottery")[1]
    w = dict(persistent=base, equal_mix=(base+other)/2, wide=broad(score),
             risk_wide=broad(score, m.sigma))
    for name, values in signals(f).items():
        w[name] = broad(spread_frame(m, f, values))
    if selected:
        w["basket"] = np.mean([w[n] for n in selected], axis=0)
        w["blend"] = .5 * (w["risk_wide"] + w["basket"])
    return w


def metrics(z, pnl, ref, symbols):
    gain = pd.Series(pnl.sum(axis=0), index=symbols)
    np.testing.assert_allclose(pnl.sum(axis=1), z.net, atol=1e-10)
    top = gain.nlargest(5)
    h = gain.clip(lower=0)
    h = h / h.sum()
    r = z.net
    cum = np.r_[0., r.cumsum()]
    return dict(net=r.sum(), joint=z.stress.sum()+z.paid.sum(), stress=z.stress.sum(),
                no_funding=r.sum()+z.paid.sum(), corr=r.corr(ref), ex5=r.sum()-top.sum(),
                share5=h.nlargest(5).sum(), effective=1/(h*h).sum(), top5=" ".join(top.index),
                dd=(cum-np.maximum.accumulate(cum)).min(), exposure=z.gross_exposure.mean(),
                fee=z.fee.sum(), slip=z.slip.sum(), funding=-z.paid.sum(),
                positive=int((r.resample("ME").sum() > 0).sum()), worst90=r.rolling(90).sum().min())


def training(rows, family):
    frame = pd.DataFrame(rows)
    train = frame[frame.year.isin([2023, 2024]) & frame.name.isin(family)]
    picks = []
    for name, g in train.groupby("name"):
        if (set(g.year) == {2023, 2024} and (g.net > 0).all() and g.joint.sum() > 0
                and g.ex5.sum() > 0 and (g["corr"].abs() < .35).all()):
            picks.append(name)
    return picks


def run(out=OUT, builder=books, prepare=features, family_names=None, limits=None):
    out.mkdir(exist_ok=True, parents=True)
    rows, minute, paths, assets = [], [], [], []
    selected = []
    for year in [2023, 2024, 2021, 2022, 2025, 2026]:
        if year in (2023, 2021, 2025):
            x, trades = source(year == 2021)
            x = prepare(x)
        m, f = market(x, trades, "all", year)
        weights = builder(m, f, selected)
        for name, w in weights.items():
            z, detail = account(m, w, detail=True)
            if name == "persistent":
                ref = z.net
            rows.append(dict(year=year, name=name, **metrics(z, detail["pnl"], ref, m.symbols)))
        pd.DataFrame(rows).to_csv(out/"hour.csv", index=False)
        if year == 2024:
            family = list(signals(f)) if family_names is None else family_names
            selected = training(rows, family)
            (out/"selection.json").write_text(json.dumps(dict(family=family, selected=selected,
                rule="2023/24 positive each, positive aggregate joint and ex5, abs corr < .35 each"), indent=2))
            print(selected, flush=True)
        print(year, flush=True)
        if year < 2025:
            continue
        cube = capacities(m, year)
        if limits is None:
            for name in ["persistent", "equal_mix", "wide", "risk_wide"]:
                weights[name+"_cap"] = weights[name]
        for name, w in weights.items():
            trace = []
            cap = .0125 if name.endswith("_cap") or name == "blend" else None
            if limits is not None:
                cap = limits.get(name)
            z = simulate(m, w, cube, 10000, cap=cap, attribution=trace)
            pnl, notion, paid, traded, raw = np.stack(trace).transpose(1, 0, 2)
            if name == "persistent":
                ref = z.net
            minute.append(dict(year=year, name=name, peak=abs(notion).max(),
                               **metrics(z, pnl, ref, m.symbols)))
            paths.append(z.assign(year=year, name=name).reset_index())
            assets.append(pd.DataFrame(dict(symbol=m.symbols, name=name, year=year, net=pnl.sum(0),
                                            peak=abs(notion).max(0), funding=-paid.sum(0),
                                            gross=raw.sum(0), turnover=traded.sum(0))))
        del cube
        pd.DataFrame(minute).to_csv(out/"minute.csv", index=False)
        for key, parts in [("daily", paths), ("assets", assets)]:
            pd.concat(parts).to_csv(out/f"{key}.csv.gz", index=False, compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    run()



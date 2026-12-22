"""Common-shock rankings. Each clock gets one vote regardless of market breadth."""
import json

import numpy as np
import pandas as pd

from recovery_events import PLAN, RESULTS
from recovery_screen import block_draws, net, read_events

DESIGN = json.loads(PLAN.with_name("recovery_peers.json").read_text())


def build_panel(x):
    x = x.loc[x.observable].copy().sort_values(["decision", "symbol"])
    x["n"] = x.groupby("decision").symbol.transform("size")
    x = x[x.n >= DESIGN["min_names"]].copy()
    if x.duplicated(["decision", "symbol"]).any():
        raise ValueError("Duplicate shock in ranking")
    x["pressure"] = x.sell_share - x.shock_sell
    x["squeeze"] = x.loss / x.vol
    x["resilience"] = x.recovery / x.shock_range
    x["attention"] = np.log(x.burst)
    x["overhang"] = x.pre_ret / x.vol
    x["quiet"] = -x.range_ratio
    if not np.isfinite(x[list(DESIGN["features"])]).all().all():
        raise ValueError("Missing factors")
    return x


def center_rank(x, col):
    r = x.groupby("decision")[col].rank()
    return r - r.groupby(x.decision).transform("mean")


def spread(x, factor, sign):
    # Direction and constituents are fixed before consulting outcome coverage.
    code = x.decision
    r = x.groupby("decision")[factor].rank(method="first", ascending=sign > 0)
    k = x.n // DESIGN["tails"]
    buy, sell = r > x.n-k, r <= k
    out = x.groupby("decision").n.first().to_frame()
    a, b = center_rank(x, factor) * sign, center_rank(x, "ret_24")
    denom = np.sqrt((a*a).groupby(code).sum() * (b*b).groupby(code).sum())
    out["missing"] = x.ret_24.isna().groupby(code).sum()
    out["ic"] = ((a*b).groupby(code).sum()/denom.where(denom > 0)).where(out.missing == 0)
    for suffix in ["24", "delay", "4"]:
        y = x["ret_"+suffix]
        gross = y.where(buy).groupby(code).mean()
        other = y.where(sell).groupby(code).mean()
        paired = y.isna().groupby(code).sum() == 0
        # Unit gross. Short cash flow = -return - fee * (2+return).
        out["net_"+suffix] = (.5*(net(gross, 10) + net(other, 10)-2*other)).where(paired)
        if suffix == "24":
            out["long10"] = net(gross, 10).where(paired)
            out["short10"] = (net(other, 10)-2*other).where(paired)
            out["gross"] = (.5*(gross-other)).where(paired)
            out["net30"] = (.5*(net(gross, 30) + net(other, 30)-2*other)).where(paired)
            hostile = y.fillna(pd.Series(np.where(buy, -1., 1.), index=x.index))
            leg = net(hostile, 10) - 2*hostile*sell
            out["stress"] = leg.where(buy | sell).groupby(code).mean()
    return out.reset_index()


def estimate(g, col):
    z = g.dropna(subset=[col])
    avg = z[col].mean()
    values = np.column_stack([z[col], np.ones(len(z))])
    v = block_draws(z.decision.dt.floor("D"), values, draws=10000)
    boot = v[:, 0]/v[:, 1]
    lo, hi = np.quantile(boot, [.025, .975])
    p = (1 + (abs(boot-avg) >= abs(avg)).sum())/(len(boot)+1)
    return {col+"_lo": lo, col+"_hi": hi, col+"_p12": min(1., 12*p)}


def main():
    x = build_panel(read_events())
    cutoff = pd.Timestamp(DESIGN["cutoff"])
    stats, ledger = [], []
    for factor in DESIGN["features"]:
        train = x.loc[x.decision + pd.Timedelta(hours=25) < cutoff]
        ref = spread(train, factor, 1).ic.mean()
        sign = 1 if ref >= 0 else -1
        z = spread(x[x.decision >= cutoff], factor, sign)
        ledger.append(z.assign(factor=factor, sign=sign))
        for period, g in [*z.groupby(z.decision.dt.year), ("later", z)]:
            means = g.drop(columns=["decision", "n", "missing"]).mean().to_dict()
            stats.append(dict(factor=factor, sign=sign, train_ic=ref, period=period,
                              groups=len(g), ic_groups=g.ic.count(), paired=g.net_24.count(),
                              assets=g.n.sum(), unresolved=g.missing.sum(), **means,
                              **estimate(g, "ic"), **estimate(g, "net_24")))
    report = pd.DataFrame(stats)
    report.to_csv(RESULTS / "peers.csv", index=False)
    pd.concat(ledger).to_csv(RESULTS / "peer_clocks.csv.gz", index=False,
                             compression={"method": "gzip", "mtime": 0})
    print(report[["factor", "sign", "train_ic", "period", "paired", "ic", "ic_p12", "gross",
                  "long10", "short10", "net_24", "net_24_p12", "net_delay", "stress"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

"""Second exploratory family. Separate directional beta from cross-sectional alpha."""
import numpy as np
import pandas as pd

from net_alpha_audit import portfolio
from net_alpha_diversify import OUT, broad, features, run, signals
from net_alpha_engine import spread_frame

TREND = ["trend28", "trend84", "alignment", "breadth28", "breadth84", "breakout",
         "residual84", "slow_reversal", "low_range_trend", "slow_strength"]
LIMITS = dict.fromkeys(["spread", "spread_risk", "wick_limit", "combined", "half_risk"], .0125)


def waterfill(weights, limit=.0125):
    """Redistribute across the same side up to available capacity. Equal side budgets."""
    if not 0 < limit <= .5:
        raise ValueError("Invalid budget")
    a = np.where(np.isfinite(weights), weights, 0.)
    budget = np.minimum(.5, limit * np.minimum((a > 0).sum(1), (a < 0).sum(1)))[:, None]
    def side(v):
        result = np.zeros_like(v, dtype=float)
        free = np.maximum(0., v)
        for _ in range(v.shape[1]):
            space = budget-result.sum(1, keepdims=True)
            proposed = free * (space / np.maximum(free.sum(1, keepdims=True), 1e-14))
            mask = proposed > limit
            if not mask.any():
                return result + proposed
            result[mask] = limit
            free[mask] = 0.
        return result
    return side(a) - side(-a)


def prepare(x):
    x = features(x)
    g = x.groupby("symbol")
    def window(col, stat):
        return getattr(g[col].rolling(84), stat)().reset_index(level=0, drop=True)
    ok = (x.day - g.day.shift(83)).eq(pd.Timedelta(days=83))
    x["long_ret"] = window("r1", "sum").where(ok)
    x["long_vol"] = np.sqrt(window("sq", "sum")).where(ok)
    x["btc"] = x.day.map(x[x.symbol == "BTCUSDT"].set_index("day").long_ret)
    return x


def directional(score, risk):
    a = np.nan_to_num(np.sign(score) / np.maximum(.004, risk))
    a = a / np.maximum(abs(a).sum(1, keepdims=True), 1e-10)
    a[(a != 0).sum(1) < 25] = 0.
    return np.clip(a, -.02, .02)


def build(m, f, selected):
    p, base = portfolio(m, f, "persistent")
    def wide(v):
        return spread_frame(m, f, v)
    spread = waterfill(broad(p))
    wick = waterfill(broad(wide(signals(f)["wick"])))
    root = waterfill(broad(p, np.sqrt(m.sigma)))
    w = dict(persistent=base, spread=spread, spread_risk=waterfill(broad(p, m.sigma)),
             half_risk=root, wick_limit=wick, combined=(root+wick)/2)
    z = f.long_ret / f.long_vol.replace(0, np.nan)
    long = wide(f.long_ret)
    short = wide(f.r28)
    for name, a in [("trend28", short), ("trend84", long)]:
        w[name] = directional(a, m.sigma)
        breadth = np.sign(a)
        count = np.isfinite(a).sum(axis=1)
        b = np.nansum(breadth, axis=1) / np.maximum(1, count)
        w["breadth"+name[5:]] = directional(np.where(np.isfinite(a), b[:, None], np.nan), m.sigma)
    w["alignment"] = directional(np.where(short*long > 0, short, 0.), m.sigma)
    w["breakout"] = directional(wide(z.where(z.abs() >= 1)), m.sigma)
    w["residual84"] = broad(wide((f.long_ret-f.beta*f.btc)/f.long_vol.replace(0, np.nan)))
    w["slow_reversal"] = broad(-long)
    w["low_range_trend"] = broad(wide(z.where(f.range_risk < f.groupby("day").range_risk.transform("median"))))
    w["slow_strength"] = broad(wide(z))
    if selected:
        w["trend_basket"] = np.mean([w[n] for n in selected], axis=0)
    return w


if __name__ == "__main__":
    run(OUT/"limits", build, prepare, TREND, LIMITS)

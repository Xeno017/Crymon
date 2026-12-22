"""Test trend diversification, directional controls and contribution risk after netting."""
import numpy as np
import pandas as pd

from net_alpha_audit import portfolio, source
from net_alpha_continuous import continuous
from net_alpha_diversify import OUT, broad, metrics
from net_alpha_engine import account, market, spread_frame
from net_alpha_fills import capacities, simulate
from net_alpha_limits import directional, waterfill
from net_alpha_screen import intervals

DEST = OUT / "transfer"


def models(m, f):
    p, base = portfolio(m, f, "persistent")
    wide = waterfill(broad(p))
    a = spread_frame(m, f, f.r28)
    trend = directional(a, m.sigma)
    passive = directional(np.where(np.isfinite(a), 1., np.nan), m.sigma)
    ratio = trend.sum(1, keepdims=True) / np.maximum(passive.sum(1, keepdims=True), 1e-9)
    timing = passive * ratio
    neutral = trend - timing
    np.testing.assert_allclose(neutral.sum(1), 0., atol=1e-10)
    return dict(persistent=base, spread=wide, trend28=trend, short_only=-passive,
                timing=timing, neutral=neutral, mix75=.75*wide+.25*trend,
                mix_neutral=.75*wide+.25*neutral, mix_timing=.75*wide+.25*timing)


def extra(z):
    monthly = z.net.resample("ME").sum()
    return dict(worst365=z.net.rolling(365).sum().min(), best5_removed=z.net.sum()-z.net.nlargest(5).sum(),
                monthly_count=len(monthly), min_month=monthly.min(), signed=z.signed.mean(),
                beta=z.beta.mean(), gross=z.gross.sum(), reserve=z.reserve.sum(),
                drift=z.drift.sum() if "drift" in z else 0., long=z.long_price.sum(), short=z.short_price.sum())


def history():
    m, f = continuous()
    stats, ledger = [], []
    for name, w in models(m, f).items():
        z, trace = account(m, w, detail=True)
        if name == "persistent":
            ref = z.net
        z["severe"] = account(m, w, gap_loss=1, funding_reserve=60).net
        z["delay"] = account(m, w, delay=1).net
        for year, part in [("all", z), *z.groupby(z.index.year)]:
            indices = z.index.get_indexer(part.index)
            stats.append(dict(name=name, year=year, severe=part.severe.sum(), delay=part.delay.sum(),
                              **metrics(part, trace["pnl"][indices], ref.loc[part.index], m.symbols),
                              **extra(part), **intervals(part, 26, draws=10000)))
        ledger.append(z.reset_index(names="day").assign(name=name))
        print(name, flush=True)
    pd.DataFrame(stats).to_csv(DEST/"continuous.csv", index=False)
    pd.concat(ledger).to_csv(DEST/"continuous_daily.csv.gz", index=False, compression={"method":"gzip","mtime":0})


def recent():
    x, trades = source()
    rows, assets, paths = [], [], []
    for year in (2025, 2026):
        m, f = market(x, trades, "all", year)
        cube = capacities(m, year)
        for name, w in models(m, f).items():
            trace = []
            cap = .0125 if name in ("spread", "mix75", "mix_neutral", "mix_timing") else None
            z = simulate(m, w, cube, 10000, cap=cap, attribution=trace)
            pnl, notion, paid, traded, raw = np.stack(trace).transpose(1, 0, 2)
            if name == "persistent":
                ref = z.net
            alt = simulate(m, w, cube, 100000, participation=.01, cap=cap)
            thin = simulate(m, w, cube, 10000, participation=.01, cap=cap)
            rows.append(dict(name=name, year=year, peak=abs(notion).max(), thin=thin.net.sum(),
                             large_thin=alt.net.sum(), partial=alt.partial.sum(), orders=alt.orders.sum(),
                             **metrics(z, pnl, ref, m.symbols), **extra(z)))
            paths.append(z.assign(name=name, year=year).reset_index())
            assets.append(pd.DataFrame(dict(symbol=m.symbols, year=year, name=name, net=pnl.sum(0),
                                            peak=abs(notion).max(0), gross=raw.sum(0), paid=paid.sum(0),
                                            turnover=traded.sum(0))))
        del cube
        print(year, flush=True)
    pd.DataFrame(rows).to_csv(DEST/"minute.csv", index=False)
    for key, frames in [("daily", paths), ("assets", assets)]:
        pd.concat(frames).to_csv(DEST/f"{key}.csv.gz", index=False, compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    recent()
    history()

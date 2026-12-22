"""Reprice entry thresholds on exactly the same historical market-cap rosters."""

import numpy as np
import pandas as pd

from cascade_large import BEGIN, DEST, STOP, STORE, execute, reference, select, summary
from net_alpha_pairs import interval

CUTS = dict(
    five=0.05,
    four=0.04,
    three=0.03,
    two_half=0.025,
    two=0.02,
    one_half=0.015,
    one=0.01,
    half=0.005,
    adaptive_6=0.005,
    adaptive_8=0.005,
    majors=0.03,
)


def threshold(x, name):
    floor = CUTS[name]
    if name == "majors":
        floor = np.where(x.symbol.isin(["BTCUSDT", "ETHUSDT"]), 0.015, 0.03)
    multiple = {"adaptive_6": 6, "adaptive_8": 8}.get(name, 4)
    return (x.ret.abs() >= np.maximum(floor, multiple * x.sigma)) & (x.ratio >= 4)


def replay(x, hit, lag):
    orders = []
    for leg, mask in [("dip", x.ret < 0), ("upside_follow", x.ret > 0)]:
        y = select(x, (hit & mask).astype(float)).assign(budget=50.0)
        orders.append(execute(y, lag, 60).assign(leg=leg))
    return pd.concat(orders).sort_values("t")


def split_replay(x, lag):
    parts = []
    for leg, mask in [("dip", x.ret < 0), ("upside_follow", x.ret > 0)]:
        picks = [select(x, (threshold(x, n) & mask).astype(float)) for n in ("three", "five")]
        both = pd.concat(picks)
        target = both[~both.index.duplicated()].copy()
        target["budget"] = both.groupby(level=0).size() * 25.0
        parts.append(execute(target, lag, 60).assign(leg=leg))
    return pd.concat(parts).sort_values("t")


def score(z, base, ref):
    p = z.groupby("day").net.sum().reindex(ref.index, fill_value=0.0) / 10000
    delta = p - base.groupby("day").net.sum().reindex(ref.index, fill_value=0.0) / 10000
    lo, hi = interval(delta.to_numpy(), 14)
    added = z.loc[~z.index.isin(base.index)]
    lost = base.loc[~base.index.isin(z.index)]
    common = z.index.intersection(base.index)
    resized = (z.loc[common, "net"] - base.loc[common, "net"]).sum()
    np.testing.assert_allclose(
        delta.sum(), (added.net.sum() - lost.net.sum() + resized) / 10000, atol=1e-10
    )
    eq = np.r_[0.0, z.groupby("t").net.sum().cumsum() / 10000]
    active = p[p != 0]
    return dict(
        **summary(z, ref),
        delta=delta.sum(),
        lo=lo,
        hi=hi,
        added=len(added),
        lost=len(lost),
        added_net=added.net.sum() / 10000,
        resized_net=resized / 10000,
        lost_net=lost.net.sum() / 10000,
        exit_dd=(eq - np.maximum.accumulate(eq)).min(),
        joint=(z.net + z.paid - 0.001 * z.turnover).sum() / 10000,
        dip=z[z.leg == "dip"].net.sum() / 10000,
        up=z[z.leg == "upside_follow"].net.sum() / 10000,
        active_pressure=active.corr(ref.persistent),
        active_trend=active.corr(ref.trend28),
    )


def run():
    panel = pd.read_csv(DEST / "roster.csv")
    ref = reference().loc[BEGIN:STOP]
    source = pd.read_csv(DEST / "sources.csv")
    assert (source.status == "ok").all() and len(source) == 430
    rows, by_coin, fills = [], [], []
    x = pd.concat(
        [pd.read_parquet(STORE / f"{r.month}_{r.symbol}.parquet") for r in source.itertuples()],
        ignore_index=True,
    )
    x = x[x.t.between(BEGIN + pd.Timedelta(hours=1), STOP + pd.Timedelta(hours=22, minutes=49))]
    x = x.assign(month=x.t.dt.strftime("%Y-%m")).merge(
        panel[["month", "symbol", "literal"]], on=["month", "symbol"], validate="m:1"
    )
    assert not x.duplicated(["symbol", "t"]).any()
    for pool, a in [("ten", x), ("literal", x[x.literal])]:
        base = {lag: replay(a, threshold(a, "five"), lag) for lag in [6, 8]}
        for name in [*CUTS, "split"]:
            for lag in base:
                z = split_replay(a, lag) if name == "split" else replay(a, threshold(a, name), lag)
                key = dict(pool=pool, rule=name, delay=lag - 5)
                if lag == 6 and pool == "ten" and name in ["three", "four", "five", "split"]:
                    fills.append(z.assign(**key))
                by_coin.append(
                    z.groupby("symbol").net.agg(["size", "sum"]).reset_index().assign(**key)
                )
                for k, g in [
                    ("all", ref),
                    *ref.groupby(ref.index.year),
                    ("recent", ref[ref.index.year >= 2025]),
                ]:
                    b = base[lag]
                    rows.append(
                        dict(
                            **key,
                            period=k,
                            **score(z[z.day.isin(g.index)], b[b.day.isin(g.index)], g),
                        )
                    )
        print(pool, flush=True)
    pd.DataFrame(rows).to_csv(DEST / "threshold.csv", index=False)
    pd.concat(by_coin).to_csv(DEST / "threshold_coins.csv", index=False)
    pd.concat(fills).to_csv(
        DEST / "threshold_fills.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()

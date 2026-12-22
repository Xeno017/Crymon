"""Second exploratory screen and within-symbol matching. Not an untouched test."""

import numpy as np
import pandas as pd

from cascade_test import (
    BEGIN,
    OUT,
    STOP,
    TRUE_START,
    TRUE_STOP,
    execute,
    load,
    reference,
    rules,
    select,
    summary,
)


def tails(x, real):
    side = np.sign(x.ret)
    absolute = x.ret.abs()
    move = (absolute >= 0.02) & (absolute >= 4 * x.sigma) & (x.ratio >= 4)
    breadth = move.groupby(x.t).transform("sum")
    closing = (x.recovery - 0.5) * side
    liquid = x.volume / x.ratio >= 100000
    raw = dict(
        large=move,
        isolated=move & (breadth == 1),
        cluster=move & (breadth >= 3),
        rejection=move & (closing <= 0.15),
        falling=move & (side < 0),
        rising=move & (side > 0),
        high_liq=move & liquid,
        extreme=move & (absolute >= 0.04),
        dry=move & (x.ratio < 10),
        stale=move & (x.past * side < -0.02),
    )
    if real:
        strong = rules(x, True)["cascade"].notna()
        force = np.where(side < 0, x.long, x.short)
        raw.update(
            big_flush=move & strong,
            crowded=strong & (force >= 100000),
            fraction=strong & (force >= x.volume * 0.05),
            cluster_flush=strong & (breadth >= 3),
        )
    return {k: -side.where(v) for k, v in raw.items()}


def study_tail(x, real):
    a, b = (TRUE_START, TRUE_STOP) if real else (BEGIN, STOP)
    x = x[
        x.t.between(a + pd.Timedelta(hours=1), b + pd.Timedelta(hours=22, minutes=49))
    ].reset_index(drop=True)
    ref = reference().loc[a:b]
    table, ledgers = [], []
    for label, sig in tails(x, real).items():
        y = select(x, sig)
        for lag, h in [(6, 15), (6, 60), (8, 60)]:
            z = execute(y, lag, h)
            keys = dict(name=label, lag=lag - 5, hold=h)
            parts = {"all": ref}
            if not real:
                parts.update({str(k): g for k, g in ref.groupby(ref.index.year)})
            else:
                parts.update(first=ref.iloc[:12], second=ref.iloc[12:])
            for k, dates in parts.items():
                table.append(dict(period=k, **keys, **summary(z[z.day.isin(dates.index)], dates)))
            ledgers.append(z.groupby("day").net.sum().reset_index().assign(**keys))
    prefix = "forced" if real else "repair"
    pd.DataFrame(table).to_csv(OUT / f"{prefix}_tails.csv", index=False)
    pd.concat(ledgers).to_csv(
        OUT / f"{prefix}_daily.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


def match(x):
    """Descriptive overlap sample; neither matched leg is a live selection rule."""
    sig = rules(x, True)
    treated = select(x, sig["cascade"])
    low = select(x, sig["low_print"])
    pooled = pd.concat([treated, low])
    features = np.log(pooled[["ret", "ratio", "sigma"]].abs())
    matches = []
    for (s, d), a in treated.groupby(["symbol", "side"]):
        b = low[(low.symbol == s) & (low.side == d)]
        if b.empty:
            continue
        distance = (
            features.loc[a.index].to_numpy()[:, None, :]
            - features.loc[b.index].to_numpy()[None, :, :]
        )
        scale = np.log([1.4, 2, 1.5])
        valid = (abs(distance) <= scale).all(axis=2)
        cost = np.sum((distance / scale) ** 2, axis=2)
        edges = sorted((cost[i, j], a.index[i], b.index[j]) for i, j in zip(*np.where(valid)))
        used = set()
        for dist, i, j in edges:
            if i not in used and j not in used:
                matches.append((i, j, dist))
                used.update([i, j])
    pairs = pd.DataFrame(matches, columns=["event", "control", "distance"])
    for tag in ["event", "control"]:
        for col in ["t", "symbol", "ret", "ratio", "sigma", "long", "short"]:
            pairs[f"{tag}_{col}"] = pairs[tag].map(pooled[col])
    stats = []
    for h in [5, 15, 60]:
        ledger = execute(pooled, 6, h)
        bp = ledger.net / ledger["size"] * 1e4
        pairs[f"effect{h}"] = pairs.event.map(bp) - pairs.control.map(bp)
        sample = pairs.dropna(subset=[f"effect{h}"])
        stats.append(
            dict(
                hold=h,
                n=len(sample),
                symbols=sample.event_symbol.nunique(),
                forced=sample.event.map(bp).mean(),
                control=sample.control.map(bp).mean(),
                delta=sample[f"effect{h}"].mean(),
                median=sample[f"effect{h}"].median(),
            )
        )
    pairs.to_csv(OUT / "pairs.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "matched.csv", index=False)


if __name__ == "__main__":
    real = pd.read_parquet(OUT / "events.parquet")
    match(real)
    study_tail(real, True)
    study_tail(load(), False)

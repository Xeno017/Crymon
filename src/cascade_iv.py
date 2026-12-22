"""Options regime tests on identical event support, including cooldown displacement."""

import numpy as np
import pandas as pd

from cascade_dvol_source import LOCAL
from cascade_large import BEGIN, DEST, STOP, STORE, reference
from cascade_threshold import replay, score
from net_alpha_data import CACHE

COINS = ["BTC", "ETH"]


def regimes(iv, rv):
    """Input rows label the beginning of each hour. Use close plus one hour of embargo."""

    def state(a):
        return (a / a.shift().rolling(24 * 60, min_periods=24 * 50).median()).mean(
            axis=1, skipna=False
        )

    rel = state(iv)
    hist = state(rv)
    diff = np.log(iv / iv.shift(6)).mean(axis=1, skipna=False)
    ratio = (iv / rv).mean(axis=1, skipna=False)
    return pd.DataFrame(
        dict(
            rel=rel,
            hist=hist,
            diff=diff,
            premium=ratio,
            btc=iv.BTC,
            eth=iv.ETH,
            rv_move=np.log(rv / rv.shift(6)).mean(axis=1, skipna=False),
        )
    ).shift(2)


def events():
    iv = pd.read_parquet(LOCAL)
    rv = {}
    for c in COINS:
        x = pd.read_parquet(CACHE / "hourly" / f"{c}USDT.parquet").close.asfreq("h")
        rv[c] = (
            np.log(x).diff().rolling(24 * 14, min_periods=24 * 12).std() * np.sqrt(365 * 24) * 100
        )
    state = regimes(iv, pd.DataFrame(rv).reindex(iv.index))
    manifest = pd.read_csv(DEST / "sources.csv")
    roster = pd.read_csv(DEST / "roster.csv")
    a = pd.concat(
        [pd.read_parquet(STORE / f"{r.month}_{r.symbol}.parquet") for r in manifest.itertuples()],
        ignore_index=True,
    )
    a = a[a.t.between(BEGIN + pd.Timedelta(hours=1), STOP + pd.Timedelta(hours=22, minutes=49))]
    a = a[(a.ret.abs() >= np.maximum(0.01, 4 * a.sigma)) & (a.ratio >= 4)].copy()
    a = a.assign(month=a.t.dt.strftime("%Y-%m"), hour=a.t.dt.floor("h")).merge(
        roster[["month", "symbol", "literal"]], on=["month", "symbol"], validate="m:1"
    )
    a = a.join(state, on="hour")
    valid = a[state.columns].notna().all(axis=1)
    a.assign(valid=valid, big=a.ret.abs() >= 0.03).groupby(
        [a.t.dt.year, "valid", "big"]
    ).size().to_csv(DEST / "iv_coverage.csv")
    print("available", valid.sum(), len(a), flush=True)
    return a[valid]


def signals(x):
    mag = x.ret.abs()
    big = mag >= 0.03
    mid = mag >= 0.015
    hot = x.rel >= 1.2
    cooling = x["diff"] < 0
    rising = x["diff"] >= 0.05
    return dict(
        fixed3=big,
        fixed2=mag >= 0.02,
        fixed15=mid,
        fixed1=mag >= 0.01,
        iv_scaled=mag >= (0.02 * x.rel).clip(0.01, 0.03),
        rv_scaled=mag >= (0.02 * x["hist"]).clip(0.01, 0.03),
        iv_inverse=mag >= (0.03 / x.rel).clip(0.01, 0.03),
        hot=big | (mid & hot),
        quiet=big | (mid & (x.rel < 0.8)),
        hot_cooling=big | (mid & hot & cooling),
        rising=big | (mid & rising),
        premium=big | (mid & (x.premium > 1.2)),
        discount=big | (mid & (x.premium < 1)),
        hot_only=mid & hot,
        dip_hot=big | ((x.ret <= -0.015) & hot),
        dip_rv_hot=big | ((x.ret <= -0.015) & (x["hist"] >= 1.2)),
        both=big | ((x.ret <= -0.015) & hot & (x["hist"] >= 1.2)),
        either=big | ((x.ret <= -0.015) & (hot | (x["hist"] >= 1.2))),
        iv_unique=big | ((x.ret <= -0.015) & hot & (x["hist"] < 1.2)),
        rv_unique=big | ((x.ret <= -0.015) & ~hot & (x["hist"] >= 1.2)),
        dip_rising=big | ((x.ret <= -0.015) & rising),
        dip_rv=big | ((x.ret <= -0.015) & (x.rv_move >= 0.05)),
        dip_unconditional=big | (x.ret <= -0.015),
        dip_native=big | ((x.ret <= -0.015) & rising & x.symbol.isin(["BTCUSDT", "ETHUSDT"])),
        dip_discount=big | ((x.ret <= -0.015) & (x.premium < 1)),
    )


def main():
    x = events()
    ref = reference().loc[BEGIN:STOP]
    rows, ledger, fills = [], [], []
    for label, z in [("ten", x), ("literal", x[x.literal])]:
        for lag in [6, 8]:
            baseline = replay(z, signals(z)["fixed3"], lag)
            for name, mask in signals(z).items():
                book = replay(z, mask, lag)
                key = dict(pool=label, delay=lag - 5, rule=name)
                if label == "ten" and lag == 6:
                    ledger.append(book.groupby("day").net.sum().reset_index().assign(rule=name))
                    if name in ("fixed3", "dip_rising", "dip_hot", "dip_rv"):
                        fills.append(
                            book.join(
                                z[["ret", "sigma", "ratio", "rel", "diff", "rv_move"]]
                            ).assign(rule=name)
                        )
                for period, g in [
                    ("all", ref),
                    ("dev", ref[ref.index.year < 2025]),
                    ("later", ref[ref.index.year >= 2025]),
                    *ref.groupby(ref.index.year),
                ]:
                    sample = book[book.day.isin(g.index)]
                    base = baseline[baseline.day.isin(g.index)]
                    rows.append(dict(**key, period=period, **score(sample, base, g)))
        print(label, flush=True)
    pd.DataFrame(rows).to_csv(DEST / "iv_screen.csv", index=False)
    pd.concat(fills).to_csv(
        DEST / "iv_fills.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.concat(ledger).to_csv(
        DEST / "iv_daily.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    main()

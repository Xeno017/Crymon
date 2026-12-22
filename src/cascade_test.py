"""Five-minute dislocations. No look-ahead at future prices for event selection."""

import numpy as np
import pandas as pd

from cascade_archive import OUT
from cascade_history import load
from net_alpha_data import RESULTS

LAGS = [(6, 5), (6, 15), (6, 60), (8, 15)]
BEGIN = pd.Timestamp("2023-04-01", tz="UTC")
STOP = pd.Timestamp("2026-11-30", tz="UTC")
TRUE_START = pd.Timestamp("2026-07-13", tz="UTC")
TRUE_STOP = pd.Timestamp("2026-08-06", tz="UTC")


def rules(x, real):
    side = np.sign(x.ret)
    shock = (x.ret.abs() >= 0.005) & (x.ret.abs() >= 2 * x.sigma) & (x.ratio >= 2)
    aggressive = (x.buy - 0.5) * side >= 0.15
    close_extreme = (x.recovery - 0.5) * side >= 0.3
    wide = shock.groupby(x.t).transform("sum") >= 3
    wick = np.where(
        (x.low <= -0.01) & (x.recovery >= 0.65),
        1.0,
        np.where((x.high >= 0.01) & (x.recovery <= 0.35), -1.0, 0.0),
    )
    wick = pd.Series(wick, index=x.index).where(x.ratio.ge(3), 0.0)
    res = dict(
        fade=-side.where(shock),
        dip=-side.where(shock & (side < 0)),
        spike=-side.where(shock & (side > 0)),
        continuation=side.where(shock),
        isolated=-side.where(shock & ~wide),
        simultaneous=-side.where(shock & wide),
        exhaustion=-side.where(shock & aggressive & ~close_extreme),
        depth_void=-side.where(shock & (x.ratio < 4) & (x.ret.abs() >= 4 * x.sigma)),
        rejected_wick=wick,
        trend_pullback=-side.where(shock & (side * x.past < -0.01)),
        panic=-side.where(shock & aggressive & close_extreme & (x.ratio >= 5)),
    )
    if real:
        sell = (x.long >= 10000) & (x.long_n >= 3) & (x.long >= 2 * x.short)
        buy = (x.short >= 10000) & (x.short_n >= 3) & (x.short >= 2 * x.long)
        forced = ((side < 0) & sell) | ((side > 0) & buy)
        res.update(
            cascade=-side.where(shock & forced),
            long_flush=-side.where(shock & forced & sell),
            short_flush=-side.where(shock & forced & buy),
            low_print=-side.where(shock & (x.long + x.short < 1000)),
            cascade_follow=side.where(shock & forced),
            forced_wick=wick.where(((wick > 0) & sell) | ((wick < 0) & buy)),
            cascade_reclaim=-side.where(shock & forced & ~close_extreme),
            cascade_extreme=-side.where(shock & forced & close_extreme),
        )
    return res


def select(x, signal):
    """One decision per symbol per 65 min. Limit simultaneous exposure by reserving 20 slots."""
    y = (
        x.assign(side=signal)
        .loc[signal.abs() == 1]
        .sort_values(["t", "ratio", "symbol"], ascending=[True, False, True])
    )
    import heapq

    last, slots, ids = {}, [], []
    for i, t, s in y[["t", "symbol"]].itertuples():
        while slots and slots[0] <= t:
            heapq.heappop(slots)
        if last.get(s, t) > t or len(slots) >= 20:
            continue
        last[s] = t + pd.Timedelta(minutes=65)
        heapq.heappush(slots, last[s])
        ids.append(i)
    return y.loc[ids]


def execute(y, lag, hold):
    """100 USDT per event on 10k initial capital. Buy/sell VWAP starts after latency."""
    side = y.side.to_numpy()

    def fill(k, d):
        q = y["v" + str(k)].to_numpy()
        bv = y["buy_v" + str(k)].to_numpy()
        v = np.where(d > 0, bv, q - bv)
        p = np.where(d > 0, y["buy_px" + str(k)], y["sell_px" + str(k)])
        return p, np.where(np.isfinite(v) & (v > 0), v, 0.0)

    price, available = fill(lag, side)
    exit_px, room = fill(lag + hold, -side)
    size = np.minimum(y.budget.to_numpy() if "budget" in y else 100.0, 0.01 * available)
    size = np.where((size >= 10) & np.isfinite(price) & (price > 0), size, 0.0)
    qty = size / np.where(size > 0, price, 1.0)
    mark = y["p" + str(lag + hold)].to_numpy()
    good = np.isfinite(exit_px) & (exit_px > 0)
    capped = np.where(good, np.minimum(qty, 0.01 * room / np.where(good, exit_px, 1.0)), 0.0)
    residual = np.maximum(0.0, qty - capped)
    missing = (~np.isfinite(mark) | (mark <= 0)) & (residual > 0)
    value = capped * np.where(good, exit_px, 0.0) + residual * np.where(
        missing, price, np.nan_to_num(mark)
    )
    value = np.where(size > 0, value, 0.0)
    cash = y[f"cash{lag}_{hold}"].to_numpy()
    paid = side * qty * np.nan_to_num(cash)
    reserve = 0.003 * size * (~np.isfinite(cash)) + residual * np.where(
        missing, price, 0.003 * mark
    )
    reserve = np.where(size > 0, np.nan_to_num(reserve), 0.0)
    turnover = size + value
    fee = 0.0005 * turnover
    sigma = y.sigma.to_numpy() / np.sqrt(5.0)
    slip = 0.0005 * turnover + sigma * (
        size * np.sqrt(size / np.maximum(1, available))
        + value * np.sqrt(np.minimum(1.0, value / np.maximum(1, room)))
    )
    gross = side * (value - size)
    net = gross - paid - reserve - fee - slip
    t = y.t + pd.Timedelta(minutes=lag)
    day = (t + pd.Timedelta(minutes=hold) - pd.Timedelta(hours=1)).dt.floor("D")
    z = pd.DataFrame(
        dict(
            t=y.t,
            day=day,
            symbol=y.symbol,
            side=side,
            size=size,
            net=net,
            gross=gross,
            fee=fee,
            slip=slip,
            paid=paid,
            reserve=reserve,
            partial=(residual > 1e-9),
            missing=missing,
            turnover=turnover,
        )
    )
    if not np.isfinite(z.net).all():
        raise ValueError("invalid cash flow")
    return z[z["size"] > 0]


def summary(z, ref):
    money = z[["gross", "net", "fee", "slip", "paid", "reserve", "turnover"]].sum() / 10000.0
    pnl = z.groupby("day").net.sum().reindex(ref.index, fill_value=0.0) / 10000.0
    np.testing.assert_allclose(pnl.sum(), money.net, atol=1e-10)
    b = np.r_[0.0, pnl.cumsum()]

    def corr(name):
        return pnl.corr(ref[name]) if pnl.std() > 0 and ref[name].std() > 0 else np.nan

    return dict(
        **money.to_dict(),
        trades=len(z),
        symbols=z.symbol.nunique(),
        partial=z.partial.sum(),
        missing=z.missing.sum(),
        active=int((pnl != 0).sum()),
        win=(z.net > 0).mean(),
        bp=1e4 * z.net.sum() / max(1.0, z["size"].sum()),
        dd=(b - np.maximum.accumulate(b)).min(),
        stress=money.net - 0.001 * money.turnover,
        no_funding=money.net + money.paid,
        ex5=money.net - z.groupby("symbol").net.sum().nlargest(5).sum() / 10000.0,
        ex3days=money.net - pnl.nlargest(3).sum(),
        pressure=corr("persistent"),
        trend=corr("trend28"),
    )


def reference():
    path = RESULTS / "diversify/transfer"
    a = pd.read_csv(path / "continuous_daily.csv.gz")
    b = pd.read_csv(path / "daily.csv.gz")
    panel = pd.concat([a, b]).drop_duplicates(["name", "day"], keep="last")
    panel["day"] = pd.to_datetime(panel.day, utc=True)
    return panel.pivot(index="day", columns="name", values="net")


def study(x, real):
    start, stop = (TRUE_START, TRUE_STOP) if real else (BEGIN, STOP)
    x = x[
        (x.t >= start + pd.Timedelta(hours=1)) & (x.t < stop + pd.Timedelta(hours=22, minutes=50))
    ].reset_index(drop=True)
    ref = reference().loc[start:stop]
    rows, paths = [], []
    for name, signal in rules(x, real).items():
        y = select(x, signal)
        for lag, hold in LAGS:
            z = execute(y, lag, hold)
            keys = dict(name=name, hold=hold, delay=lag - 5)
            periods = {"all": ref}
            if not real:
                periods.update({str(k): v for k, v in ref.groupby(ref.index.year)})
            else:
                periods.update({"first": ref.iloc[:12], "second": ref.iloc[12:]})
            for period, dates in periods.items():
                sample = z[z.day.isin(dates.index)]
                rows.append(dict(**keys, period=period, **summary(sample, dates)))
            if lag == 6 and hold == 15:
                paths.append(
                    z.assign(name=name)
                    if real
                    else z.groupby("day")[
                        ["net", "gross", "fee", "slip", "paid", "reserve", "turnover"]
                    ]
                    .sum()
                    .reset_index()
                    .assign(name=name)
                )
    prefix = "snap" if real else "liquidity"
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}.csv", index=False)
    pd.concat(paths).to_csv(
        OUT / ("snap_fills.csv.gz" if real else "liquidity_daily.csv.gz"),
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    import sys

    if "--history" in sys.argv:
        study(load(), False)
    else:
        study(pd.read_parquet(OUT / "events.parquet"), True)

"""Long inverse options with fixed initial USD notional per leg."""

import numpy as np
import pandas as pd

from otm_source import CACHE, OUT, signals


def payoff(side, k, end, start, days):
    intrinsic = np.maximum((1 if side == "C" else -1) * (end - k), 0)
    return (intrinsic - np.minimum((0.00015 if days == 7 else 0) * end, 0.125 * intrinsic)) / start


def debit(ask):
    return ask + min(0.0003, 0.125 * ask)


def choose(chain, side, qty):
    d = chain.delta.abs()
    sign = 1 if side == "C" else -1
    ok = (
        chain.side.eq(side)
        & (chain.delta * sign > 0)
        & (sign * (chain.k - chain.index_price) > 0)
        & d.between(0.03, 0.12)
        & (chain.best_ask_amount >= qty)
        & (chain.best_ask_price > 0)
        & (chain.best_bid_price >= 0)
        & (chain.best_bid_price <= chain.best_ask_price)
    )
    return (
        chain[ok]
        .assign(distance=(d[ok] - 0.075).abs())
        .sort_values(["distance", "instrument_name"])
        .head(1)
    )


def delivery(s):
    x = pd.read_csv(CACHE / (s + ".csv"))
    return pd.Series(x.delivery_price.values, index=pd.to_datetime(x.date, utc=True))


def actual(low, tenors=(1, 3, 7)):
    rows = []
    for date in pd.read_csv(OUT / "pins.csv").day:
        day = pd.Timestamp(date, tz="UTC")
        x = pd.read_parquet(CACHE / (date + ".parquet"))
        x[["coin", "expiry", "k", "side"]] = x.instrument_name.str.split("-", expand=True)
        x["k"] = x.k.astype(float)
        x["expiry"] = pd.to_datetime(x.expiry, format="%d%b%y", utc=True)
        for s in ["BTC", "ETH"]:
            if not low.loc[day, s]:
                continue
            for tenor in tenors:
                expiry = day + pd.Timedelta(days=tenor)
                end = delivery(s).loc[expiry]
                chain = x[(x.coin == s) & (x.expiry == expiry)]
                legs = {}
                for side in ["C", "P"]:
                    pick = choose(chain, side, 0.1 if s == "BTC" else 1)
                    if pick.empty:
                        continue
                    p = pick.iloc[0]
                    ask = p.best_ask_price
                    tick = 0.0001 if ask < 0.005 else 0.0005
                    pay = payoff(side, p.k, end, p.index_price, tenor)
                    legs[side] = dict(
                        liquid=int(p.best_bid_price >= ask * 0.5),
                        cost=debit(ask),
                        stress=debit(ask + tick),
                        pay=pay,
                    )
                    rows.append(
                        dict(
                            day=date,
                            coin=s,
                            tenor=tenor,
                            side=side,
                            contract=p.instrument_name,
                            time=p.time,
                            delta=p.delta,
                            ask=ask,
                            bid=p.best_bid_price,
                            depth=p.best_ask_amount,
                            iv=p.ask_iv,
                            spot=p.index_price,
                            end=end,
                            **legs[side],
                        )
                    )
                if len(legs) == 2:
                    rows.append(
                        dict(
                            day=date,
                            coin=s,
                            tenor=tenor,
                            side="CP",
                            liquid=min(legs["C"]["liquid"], legs["P"]["liquid"]),
                            **{k: legs["C"][k] + legs["P"][k] for k in ("cost", "stress", "pay")},
                        )
                    )
    return pd.DataFrame(rows)


def report(x):
    rows = []
    for (s, h, side), a in x.groupby(["coin", "tenor", "side"]):
        net = a.pay - a.cost
        rows.append(
            dict(
                coin=s,
                days=h,
                side=side,
                n=len(a),
                wins=(net > 0).sum(),
                worthless=(a.pay == 0).sum(),
                mean_cost_bp=a.cost.mean() * 10000,
                mean_pay_bp=a.pay.mean() * 10000,
                roi=net.sum() / a.cost.sum(),
                stress_roi=a.pay.sum() / a.stress.sum() - 1,
                ex_best=net.drop(net.idxmax()).sum() / a.cost.drop(net.idxmax()).sum()
                if len(a) > 1
                else np.nan,
            )
        )
    return pd.DataFrame(rows)


def history(low):
    rows = []
    for s in ["BTC", "ETH"]:
        p = delivery(s)
        days = low.loc["2023-01-01":"2026-11-22"].index
        for h in (1, 3, 7):
            start = p.loc[days].to_numpy()
            end = p.loc[days + pd.Timedelta(days=h)].to_numpy()
            for width in (0.05, 0.1):
                value = payoff("C", start * (1 + width), end, start, h) + payoff(
                    "P", start * (1 - width), end, start, h
                )
                for state in (True, False):
                    sample = value[low.loc[days, s].to_numpy() == state]
                    rows.append(
                        dict(
                            coin=s,
                            days=h,
                            width=width,
                            low=state,
                            n=len(sample),
                            hits=(sample > 0).sum(),
                            breakeven_bp=sample.mean() * 10000,
                            ex_best_bp=(sample.sum() - sample.max()) / (len(sample) - 1) * 10000,
                        )
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    low = signals()
    x = actual(low)
    x.to_csv(OUT / "orders.csv", index=False)
    report(x[x.liquid == 1]).to_csv(OUT / "spread.csv", index=False)
    a = report(x)
    a.to_csv(OUT / "summary.csv", index=False)
    b = history(low)
    b.to_csv(OUT / "payoff.csv", index=False)
    print(a.round(3).to_string(index=False))
    print(b[b.width == 0.1].round(2).to_string(index=False))

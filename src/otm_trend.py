"""Friday 08:00 trend decision, 08:20 entry, Monday settlement."""

import numpy as np
import pandas as pd

from otm import actual, delivery, report
from otm_source import OUT, signals


def trend(prices, days):
    now = prices.reindex(days).to_numpy()
    past = prices.reindex(days - pd.Timedelta(days=30)).to_numpy()
    if not (np.isfinite([now, past]) & (np.array([now, past]) > 0)).all():
        raise ValueError("Missing current or 30-day price")
    r = now / past - 1
    return pd.DataFrame(
        dict(
            start=now,
            past=past,
            r30=r,
            signal=np.select([r > 0, r < 0], ["C", "P"], default="flat"),
        ),
        index=days,
    )


def classify(x):
    x = x.loc[(x.tenor == 3) & (x.signal != "flat")].copy()
    x["rule"] = np.select(
        [x.side == x.signal, x.side == "CP"], ["trend", "both"], default="reverse"
    )
    x["paired"] = x.groupby(["coin", "day"]).rule.transform("nunique").eq(3)
    return x


def main():
    low = signals()
    frames = []
    history = []
    for coin in ("BTC", "ETH"):
        p = delivery(coin)
        days = low.loc["2023-01-01":"2026-11-22"].index
        t = trend(p, days)
        frames.append(t.assign(coin=coin, day=days.strftime("%Y-%m-%d")))
        ret = p.loc[days + pd.Timedelta(days=3)].to_numpy() / t.start - 1
        aligned = ret * np.sign(t.r30)
        for state in (True, False):
            a = aligned[(low.loc[days, coin] == state) & t.r30.ne(0)]
            for width in (0.05, 0.1):
                for rule, d in [("trend", 1), ("reverse", -1)]:
                    pay = (a * d - width).clip(lower=0) * 10000
                    history.append(
                        dict(
                            coin=coin,
                            low=state,
                            width=width,
                            rule=rule,
                            n=len(a),
                            right=(a * d > 0).sum(),
                            itm=(pay > 0).sum(),
                            mean_bp=pay.mean(),
                            ex_best_bp=(pay.sum() - pay.max()) / (len(pay) - 1),
                        )
                    )
    x = actual(low, tenors=(3,))
    x = x.merge(
        pd.concat(frames, ignore_index=True), how="left", on=["day", "coin"], validate="many_to_one"
    )
    assert x.signal.notna().all()
    orders = classify(x)
    sign = orders.side.map({"C": 1, "P": -1})
    strike = pd.to_numeric(orders.contract.str.split("-").str[2])
    orders["aligned_move"] = sign * (orders.end / orders.spot - 1)
    orders["required_move"] = sign * (strike / orders.spot - 1) + orders.cost
    orders.to_csv(OUT / "trend3_orders.csv", index=False)
    results = []
    for sample, data in [
        ("all", orders),
        ("paired", orders[orders.paired]),
        ("spread", orders[orders.liquid == 1]),
    ]:
        results.append(report(data.assign(side=data.rule)).assign(sample=sample))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(OUT / "trend3_summary.csv", index=False)
    hist = pd.DataFrame(history)
    hist.to_csv(OUT / "trend3_history.csv", index=False)
    print(
        table[
            ["coin", "sample", "side", "n", "wins", "mean_cost_bp", "roi", "stress_roi", "ex_best"]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(hist[hist.low].round(3).to_string(index=False))
    print(
        orders[orders.rule == "trend"][["day", "coin", "r30", "contract", "ask", "pay"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

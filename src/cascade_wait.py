"""Paired event study with an hour-matched IV control."""

import numpy as np
import pandas as pd

from cascade_dvol_source import LOCAL
from cascade_test import OUT, TRUE_START, TRUE_STOP, execute, reference, summary
from cascade_wait_data import cohort


def timing(events, iv):
    h = events.dt.floor("h")
    m = np.log(iv[["BTC", "ETH"]].where(iv[["BTC", "ETH"]] > 0)).mean(axis=1, skipna=False)

    def at(k):
        return pd.Series(m.reindex(h + pd.Timedelta(hours=k)).to_numpy(), index=h.index)

    return pd.DataFrame({"rise": at(0) - at(-1), "follow": at(1) - at(0)})


def capacity(y):
    return (
        y.sort_values(["event", "ratio", "symbol"], ascending=[True, False, True])
        .groupby("entry")
        .head(20)
    )


def main():
    raw = cohort()
    prices = pd.read_parquet(OUT / "wait_prices.parquet").loc[raw.index]
    for key in ["symbol", "event", "side", "entry"]:
        pd.testing.assert_series_equal(raw[key], prices[key])
    ref = reference().loc[TRUE_START:TRUE_STOP]
    assert len(ref) == 25
    iv = pd.read_parquet(LOCAL)
    ranks = pd.read_csv(OUT / "large/roster.csv")
    names = pd.MultiIndex.from_frame(ranks.loc[ranks.ten, ["month", "symbol"]])
    ten = pd.MultiIndex.from_arrays([raw.event.dt.strftime("%Y-%m"), raw.symbol]).isin(names)
    rows = []
    logs = []
    for pool, base in [("ten", raw[ten]), ("broad", raw)]:
        y = capacity(base)
        z = prices.loc[y.index]
        d = timing(y.event, iv)
        if d.isna().any().any():
            raise ValueError("Incomplete IV")
        print(pool, len(base), len(y), y.symbol.nunique())
        pre = timing(y.event - pd.Timedelta(hours=3), iv)
        assert not pre.isna().any().any()
        up = d.rise.gt(0)
        down = d.follow.lt(0)
        filters = {
            "direct_pre_cool": (pre.rise > 0) & (pre.follow < 0),
            "direct_pre_other": (pre.rise > 0) & (pre.follow >= 0),
            "wait": up | ~up,
            "cool": down,
            "rise_cool": up & down,
            "rise_other": up & ~down,
            "no_rise_cool": ~up & down,
            "no_rise_other": ~up & ~down,
        }
        for hold in (15, 60):
            early = execute(y, 6, hold)
            late = execute(z, 1, hold)
            for rule, mask in [("direct", filters["wait"]), *filters.items()]:
                attempts = y[mask]
                trades = early if rule.startswith("direct") else late
                trades = trades.loc[trades.index.isin(attempts.index)]
                for direction, sign in [("both", 0), ("long", 1), ("short", -1)]:
                    a = attempts if not sign else attempts[attempts.side == sign]
                    b = trades if not sign else trades[trades.side == sign]
                    stats = summary(b, ref)
                    first = b.loc[b.day < ref.index[12], "net"].sum() / 10000
                    rows.append(
                        dict(
                            pool=pool,
                            hold=hold,
                            rule=rule,
                            direction=direction,
                            attempts=len(a),
                            hours=a.entry.nunique(),
                            first=first,
                            last=stats["net"] - first,
                            **stats,
                        )
                    )
                if rule in ("direct", "wait"):
                    log = attempts[["symbol", "event", "side", "entry"]].copy()
                    if rule == "direct":
                        log = log.join(pre)
                        log["entry"] = log.event + pd.Timedelta(minutes=6)
                    else:
                        log = log.join(d)
                    logs.append(
                        log.join(trades.drop(columns=["t", "symbol", "side"])).assign(
                            pool=pool, hold=hold, rule=rule
                        )
                    )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "wait_summary.csv", index=False)
    pd.concat(logs).to_csv(OUT / "wait_orders.csv.gz", index=False)
    print(
        result.query("direction=='both' and rule in ['direct','wait','rise_cool','rise_other']")[
            ["pool", "hold", "rule", "trades", "bp", "net", "first", "last"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

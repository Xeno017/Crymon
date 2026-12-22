"""Risk budget comparison on identical events and equal total entry notionals."""
import json

import numpy as np
import pandas as pd

from recovery_card import CARD, probability
from recovery_events import OUT, RESULTS
from recovery_forecast import features
from recovery_screen import net


def schedule(z, card):
    signal = features(z[(z.arm == "ordinary") & z.confirmed & (z.year == 2026)], True)
    for model in ["baseline", "range"]:
        score = probability(signal, card[model])
        signal[model] = np.where(score >= card[model]["cutoff"], .5, 1.)
    diff = signal.sort_values("decision").groupby("symbol").decision.diff()
    if diff.lt(pd.Timedelta(minutes=70)).any():
        raise ValueError("Overlapping position")
    signal["entry_time"] = signal.detected + pd.Timedelta(minutes=6)
    signal["day"] = signal.entry_time.dt.floor("D")
    return signal


def replay_sleeves(formed, name, sleeves, no_crossing):
    all_rows = formed.copy()
    if no_crossing:
        all_rows = all_rows[all_rows.entry_time.dt.minute < 30].copy()
        for fee in (10, 30):
            all_rows[f"net{fee}"] = net(all_rows.ret_6, fee)
    valid = all_rows.dropna(subset=["net10", "net30", "mae_6"]).copy()
    if valid.empty:
        raise ValueError("No cost-observed sample")
    valid["constant"] = valid["range"].mean()
    valid["baseline"] *= valid["range"].mean() / valid.baseline.mean()
    if not np.allclose(valid[["constant", "baseline", "range"]].sum(), valid["range"].sum()):
        raise ArithmeticError("Different total notional")
    dates = pd.date_range("2026-01-01", "2026-11-30", tz="UTC")
    summary, paths = [], []
    for strategy in ["constant", "baseline", "range"]:
        w = valid[strategy]
        daily = pd.DataFrame({"entry_notional": w/sleeves, "price_net10": w*valid.net10/sleeves,
                              "price_net30": w*valid.net30/sleeves,
                              "weighted_tail": w*(valid.mae_6 <= -.01)/sleeves,
                              "path_loss": -w*valid.mae_6.clip(upper=0)/sleeves,
                              "day": valid.day}).groupby("day").sum()
        if not daily.index.isin(dates).all():
            raise ValueError("Day outside reporting period")
        daily = daily.reindex(dates, fill_value=0).rename_axis("day").reset_index()
        key = dict(sample=name, strategy=strategy, no_hour_cross=no_crossing)
        paths.append(daily.assign(**key))
        total = daily.entry_notional.sum()
        pnl = daily.price_net10
        path = np.r_[0., pnl.cumsum().to_numpy()]
        summary.append(dict(**key, formed=len(formed), eligible=len(all_rows), complete=len(valid),
                            excluded=len(all_rows)-len(valid), entry_notional=total,
                            weighted_tail=daily.weighted_tail.sum()/total,
                            path_loss_bp=1e4*daily.path_loss.sum()/total,
                            bp_per_entry=1e4*pnl.sum()/total,
                            stress_bp_per_entry=1e4*daily.price_net30.sum()/total,
                            worst_day=pnl.min(), drawdown_fixed_cash=(path-np.maximum.accumulate(path)).min(),
                            es5=pnl.nsmallest(int(np.ceil(.05*len(pnl)))).mean(),
                            arithmetic_net10=pnl.sum(), arithmetic_net30=daily.price_net30.sum()))
    return summary, paths


def main():
    card = json.loads(CARD.read_text())
    rows, paths = [], []
    for group, names, n in [("fixed", ["minutes", "replicas", "challenges"], 30),
                            ("rotation", ["rotation"], 20)]:
        data = pd.concat([pd.read_parquet(OUT/f"{name}.parquet") for name in names], ignore_index=True)
        formed = schedule(data, card)
        for no_cross in (False, True):
            result, daily = replay_sleeves(formed, group, n, no_cross)
            rows.extend(result)
            paths.extend(daily)
    report = pd.DataFrame(rows)
    pd.concat(paths).to_csv(RESULTS / "sizing_daily.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    report.to_csv(RESULTS / "sizing.csv", index=False)
    print(report.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

"""Pilot archived5m taker ratio against independent hourly kline buy share."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd

from research_derivatives import ROOT


def main():
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    rows = []
    for symbol in symbols:
        observations = []
        for day in pd.date_range("2024-01-01", "2024-01-31"):
            path = ROOT / f"data/derivatives/metrics/{symbol}-metrics-{day:%Y-%m-%d}.zip"
            if not path.exists():
                continue
            with zipfile.ZipFile(path) as archive:
                data = pd.read_csv(archive.open(archive.namelist()[0]),
                    usecols=["create_time", "sum_taker_long_short_vol_ratio"])
            data["label"] = pd.to_datetime(data.create_time, utc=True)
            data["log_ratio"] = np.log(pd.to_numeric(data.sum_taker_long_short_vol_ratio,
                errors="coerce").where(lambda x: x > 0))
            observations.append(data[["label", "log_ratio"]])
        if not observations:
            continue
        data = pd.concat(observations).sort_values("label")
        if data.label.duplicated().any():
            raise ValueError(f"Conflicting taker labels: {symbol}")
        # 2023-24 source labels the END of each5min flow window, as reported
        # by a repository issue. This is audited empirically, not official proof.
        data["hour"] = (data.label - pd.Timedelta(nanoseconds=1)).dt.floor("h")
        metric = data.groupby("hour").agg(metric_log_mean=("log_ratio", "mean"),
                                          metric_count=("log_ratio", "count"))
        path = ROOT / f"data/derivatives/klines/{symbol}-1h-2024-01.zip"
        if not path.exists():
            continue
        with zipfile.ZipFile(path) as archive:
            kline = pd.read_csv(archive.open(archive.namelist()[0]),
                usecols=["open_time", "quote_volume", "taker_buy_quote_volume"])
        kline.index = pd.to_datetime(kline.open_time, unit="ms", utc=True)
        sell = kline.quote_volume - kline.taker_buy_quote_volume
        kline["kline_log_ratio"] = np.log(kline.taker_buy_quote_volume.where(lambda x: x > 0) /
                                       sell.where(sell > 0))
        paired = metric.join(kline[["kline_log_ratio"]], how="inner")
        complete = paired.loc[(paired.metric_count == 12) &
                              paired.metric_log_mean.notna() & paired.kline_log_ratio.notna()]
        rows.append({"symbol": symbol, "source_snapshots": len(data),
            "complete_hours": len(complete),
            "hourly_log_ratio_correlation": complete.metric_log_mean.corr(complete.kline_log_ratio),
            "direction_agreement_fraction": (np.sign(complete.metric_log_mean) ==
                                             np.sign(complete.kline_log_ratio)).mean(),
            "source_nonpositive_fraction": data.log_ratio.isna().mean()})
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "outputs/taker_field_pilot.csv", index=False)
    (ROOT / "outputs/taker_field_pilot_protocol.json").write_text(json.dumps({
        "type": "source-only pilot, no return screening", "period": "January2024, fixed50",
        "comparison": "mean log archived5m ratio grouped to ending hour vs log kline taker-buy quote / taker-sell quote for same completed hour",
        "timing": "2023-24 end-label interpretation from user report in official source repository; not exchange confirmation; prospective use requires delayed publication assumption",
        "source_issue": "https://github.com/binance/binance-public-data/issues/491",
        "limitations": "correlation does not prove exact numerator/denominator units or live availability; hourly ratio of sums differs from mean of5m ratios"
    }, indent=2), encoding="utf-8")
    print(result[["complete_hours", "hourly_log_ratio_correlation",
                  "direction_agreement_fraction"]].describe().to_string(), flush=True)


if __name__ == "__main__":
    main()

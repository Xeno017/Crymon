"""Historical price/volume proxy for a countertrend shakeout; no liquidation labels."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research_derivatives import ROOT, load_kind


def main() -> None:
    out = ROOT / "outputs"
    protocol = {
        "status": "running", "type": "exploratory price-only proxy; reused 2023-2024",
        "trend": "previous24h close return excluding current shock, sign fixed before shock",
        "event": "current1h return opposed to trend by at least 2.5 times prior168h hourly volatility; prior trend at least 1 daily volatility; current quote volume at least twice prior24h median",
        "entry": "next hour open proxy plus a one-extra-hour delayed-entry stress", "horizons_hours": [4, 24],
        "outcome": "pre-shock trend sign times forward futures price return; excludes funding and costs",
        "sampling": "first event per symbol after a 24h cooldown; all event hours allowed",
        "matched_control": "same symbol, calendar month and prior-trend direction, strong trend and at least2x volume, without adverse shock; descriptive only",
        "warning": "no historical liquidation observations; this is not a liquidation factor or a tradable backtest",
    }
    path = out / "shakeout_proxy_protocol.json"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    raw = load_kind("klines")
    grid = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    def wide(field: str) -> pd.DataFrame:
        return raw.pivot(columns="symbol", values=field).reindex(index=grid, columns=symbols)
    close, op, quote = wide("close"), wide("open"), wide("quote_volume")
    hour_return = close.pct_change(fill_method=None)
    prior_vol = hour_return.shift(1).rolling(168, min_periods=168).std()
    trend = close.shift(1) / close.shift(25) - 1
    direction = np.sign(trend)
    volume_multiple = quote / quote.shift(1).rolling(24, min_periods=24).median().replace(0, np.nan)
    eligible = (trend.abs() >= prior_vol * np.sqrt(24)) & (direction * hour_return <= -2.5 * prior_vol) & (volume_multiple >= 2)
    rows = []
    for symbol in symbols:
        candidates = grid[eligible[symbol].fillna(False).to_numpy()]
        last = pd.Timestamp("2000-01-01", tz="UTC")
        for t in candidates:
            if t - last < pd.Timedelta(hours=24):
                continue
            last = t
            i = grid.get_loc(t)
            for horizon in (4, 24):
                if i + horizon + 2 >= len(grid):
                    continue
                entry, exit_price = op.at[grid[i + 1], symbol], op.at[grid[i + horizon + 1], symbol]
                delayed_entry = op.at[grid[i + 2], symbol]
                delayed_exit = op.at[grid[i + horizon + 2], symbol]
                if not np.isfinite(entry + exit_price + delayed_entry + delayed_exit) or min(entry, delayed_entry) <= 0:
                    continue
                rows.append({"symbol": symbol, "event_time": t, "horizon_hours": horizon,
                             "direction": "uptrend_dip" if direction.at[t, symbol] > 0 else "downtrend_spike",
                             "trend_24h": trend.at[t, symbol], "shock_1h": hour_return.at[t, symbol],
                             "shock_sigma": abs(hour_return.at[t, symbol]) / prior_vol.at[t, symbol],
                             "volume_multiple": volume_multiple.at[t, symbol],
                             "directional_forward_return": direction.at[t, symbol] * (exit_price / entry - 1),
                             "directional_delayed_return": direction.at[t, symbol] * (delayed_exit / delayed_entry - 1)})
    events = pd.DataFrame(rows)
    # Match each event to the same coin/month/pre-trend direction and elevated
    # volume without an adverse shock. This is descriptive, not a causal match.
    controls = []
    trend_strong = trend.abs() >= prior_vol * np.sqrt(24)
    for horizon in (4, 24):
        forward = op.shift(-(horizon + 1)) / op.shift(-1) - 1
        control_mask = trend_strong & volume_multiple.ge(2) & ~eligible & forward.notna()
        directional = (direction * forward).where(control_mask)
        frame = directional.stack().rename("control_return").reset_index()
        frame.columns = ["event_time", "symbol", "control_return"]
        frame["month"] = frame.event_time.dt.strftime("%Y-%m")
        frame["direction"] = np.where(
            direction.stack().reindex(pd.MultiIndex.from_frame(frame[["event_time", "symbol"]])).to_numpy() > 0,
            "uptrend_dip", "downtrend_spike")
        frame["horizon_hours"] = horizon
        controls.append(frame.groupby(["symbol", "month", "direction", "horizon_hours"]).control_return
                        .agg(["mean", "size"]).reset_index().rename(
                            columns={"mean": "matched_control_mean", "size": "matched_control_hours"}))
    events["month"] = pd.to_datetime(events.event_time, utc=True).dt.strftime("%Y-%m")
    events = events.merge(pd.concat(controls, ignore_index=True),
                          on=["symbol", "month", "direction", "horizon_hours"], how="left",
                          validate="many_to_one")
    events["excess_vs_control"] = events.directional_forward_return - events.matched_control_mean
    events.to_csv(out / "shakeout_proxy_events.csv.gz", index=False, compression="gzip")
    summary = events.groupby(["direction", "horizon_hours"]).agg(
        events=("directional_forward_return", "size"),
        symbols=("symbol", "nunique"),
        mean_directional_return=("directional_forward_return", "mean"),
        median_directional_return=("directional_forward_return", "median"),
        favorable_fraction=("directional_forward_return", lambda x: (x > 0).mean()),
        mean_delayed_return=("directional_delayed_return", "mean"),
        matched_events=("excess_vs_control", "count"),
        mean_excess_vs_control=("excess_vs_control", "mean"),
    ).reset_index()
    summary.to_csv(out / "shakeout_proxy_summary.csv", index=False)
    protocol["status"] = "completed"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

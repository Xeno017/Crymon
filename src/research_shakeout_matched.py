"""Post-screen covariate-matched audit of the existing shakeout events."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research_derivatives import ROOT, load_kind


def block_interval(dates, values, year, draws=2000, seed=47):
    """Calendar 14-day circular blocks; preserve same-day cross-coin clustering."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D", tz="UTC")
    frame = pd.DataFrame({"day": dates.dt.floor("D"), "value": values}).dropna()
    grouped = frame.groupby("day").value.agg(["sum", "count"]).reindex(days, fill_value=0)
    sums, counts = grouped["sum"].to_numpy(), grouped["count"].to_numpy()
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        starts = rng.integers(0, len(days), size=int(np.ceil(len(days) / 14)))
        chosen = np.concatenate([(start + np.arange(14)) % len(days) for start in starts])[:len(days)]
        n = counts[chosen].sum()
        if n:
            estimates.append(sums[chosen].sum() / n)
    return np.quantile(estimates, [0.025, 0.975])


def nearest_control(event, candidates, k=5):
    """Match using only pre-event covariates, never future returns."""
    if candidates.empty:
        return np.nan, np.nan, 0, np.nan
    features = ["prior_vol", "trend_strength", "btc_prior_return"]
    pool = candidates.dropna(subset=features + ["forward", "btc_forward"])
    if pool.empty:
        return np.nan, np.nan, 0, np.nan
    scales = pool[features].std().replace(0, np.nan).fillna(1).clip(lower=1e-8)
    distance = (((pool[features].astype(float) - event[features].astype(float)) /
                 scales) ** 2).sum(axis=1).astype(float)
    selected = pool.loc[distance.nsmallest(k).index]
    return (selected.forward.mean(), (selected.forward - selected.btc_forward).mean(),
            len(selected), distance.loc[selected.index].mean())


def main():
    out = ROOT / "outputs"
    events = pd.read_csv(out / "shakeout_proxy_events.csv.gz", parse_dates=["event_time"])
    events = events.loc[(events.direction == "uptrend_dip") &
                         (events.horizon_hours == 24)].copy()
    raw = load_kind("klines")
    grid = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    def wide(field):
        return raw.pivot(columns="symbol", values=field).reindex(index=grid, columns=symbols)
    close, op, quote = wide("close"), wide("open"), wide("quote_volume")
    hourly = close.pct_change(fill_method=None)
    prior_vol = hourly.shift(1).rolling(168, min_periods=168).std()
    trend = close.shift(1) / close.shift(25) - 1
    volume_multiple = quote / quote.shift(1).rolling(24, min_periods=24).median().replace(0, np.nan)
    btc_prior = close.BTCUSDT.shift(1) / close.BTCUSDT.shift(25) - 1
    btc_forward = op.BTCUSDT.shift(-25) / op.BTCUSDT.shift(-1) - 1
    forward = op.shift(-25) / op.shift(-1) - 1
    shock = (trend.gt(0) & trend.ge(prior_vol * np.sqrt(24)) &
             hourly.le(-2.5 * prior_vol) & volume_multiple.ge(2))
    rows = []
    for symbol in symbols:
        base = pd.DataFrame({"event_time": grid, "prior_vol": prior_vol[symbol].to_numpy(),
            "trend_strength": trend[symbol].to_numpy(),
            "btc_prior_return": btc_prior.to_numpy(),
            "forward": forward[symbol].to_numpy(),
            "btc_forward": btc_forward.to_numpy()})
        base["month"] = base.event_time.dt.strftime("%Y-%m")
        control = base.loc[(trend[symbol] >= prior_vol[symbol] * np.sqrt(24)).to_numpy() &
                           volume_multiple[symbol].ge(2).to_numpy() &
                           ~shock[symbol].fillna(False).to_numpy()].copy()
        # Keep candidate controls away from any adverse-shock hour for this coin.
        shock_hours = grid[shock[symbol].fillna(False).to_numpy()].as_unit("ns").asi8
        if len(shock_hours):
            t = pd.DatetimeIndex(control.event_time).as_unit("ns").asi8
            j = np.searchsorted(shock_hours, t)
            left = np.where(j > 0, t - shock_hours[np.maximum(j - 1, 0)], np.iinfo(np.int64).max)
            right = np.where(j < len(shock_hours),
                             shock_hours[np.minimum(j, len(shock_hours) - 1)] - t,
                             np.iinfo(np.int64).max)
            control = control.loc[np.minimum(left, right) > pd.Timedelta(hours=24).value]
        for event in events.loc[events.symbol == symbol].itertuples(index=False):
            source = base.loc[base.event_time == event.event_time]
            if source.empty:
                continue
            match = control.loc[control.month == event.month]
            control_mean, idio_control, n, distance = nearest_control(source.iloc[0], match)
            idio_event = event.directional_forward_return - source.btc_forward.iloc[0]
            rows.append({"symbol": symbol, "event_time": event.event_time,
                "year": event.event_time.year, "forward": event.directional_forward_return,
                "control": control_mean, "excess": event.directional_forward_return - control_mean,
                "btc_forward": source.btc_forward.iloc[0],
                "btc_adjusted_excess": idio_event - idio_control,
                "matches": n, "mean_scaled_distance": distance})
    detail = pd.DataFrame(rows)
    detail.to_csv(out / "shakeout_matched_events.csv.gz", index=False, compression="gzip")
    report = []
    for year, group in detail.groupby("year"):
        matched = group.dropna(subset=["excess"])
        low, high = block_interval(matched.event_time, matched.excess, year)
        idio = matched.loc[matched.symbol != "BTCUSDT"]
        idio_low, idio_high = block_interval(idio.event_time, idio.btc_adjusted_excess, year)
        report.append({"year": year, "events": len(group), "matched_events": len(matched),
            "symbols": matched.symbol.nunique(), "mean_forward": matched.forward.mean(),
            "mean_control": matched.control.mean(), "mean_excess": matched.excess.mean(),
            "block14_low": low, "block14_high": high,
            "btc_adjusted_excess_ex_btc": idio.btc_adjusted_excess.mean(),
            "btc_adjusted_block14_low": idio_low, "btc_adjusted_block14_high": idio_high,
            "median_match_distance": matched.mean_scaled_distance.median()})
    summary = pd.DataFrame(report)
    summary.to_csv(ROOT / "docs/results/shakeout_matched_robustness.csv", index=False)
    (ROOT / "docs/results/shakeout_matched_protocol.json").write_text(json.dumps({
        "status": "completed", "type": "post-screen descriptive; reused 2023-2024",
        "event": "unchanged original uptrend-dip 24h events",
        "control": "same symbol/month/positive trend/high volume, non-shock and more than24h from any adverse shock; five nearest by prior168h volatility, prior24h trend and BTC prior24h return, standardized within pool",
        "inference": "2000 circular 14-calendar-day block resamples per year; same-day cross-coin events stay together",
        "market_adjustment": "diagnostic only: subtract simultaneous BTC24h return from each non-BTC event and matched-control outcome; unit BTC beta assumed, not fitted",
        "limitations": "no liquidation observations, funding, fees, spread or executable fills; retrospective matching is descriptive, not a prospective trading rule"
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

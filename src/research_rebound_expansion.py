"""Fixed-rule rebound event audit across original50 and disclosed outside26."""
from __future__ import annotations

import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

from research_derivatives import ROOT, load_kind
from research_shakeout_matched import block_interval, nearest_control


def load_outside(symbols):
    old = pd.read_csv(ROOT / "outputs/historical_prices_content.csv")
    newer = pd.read_csv(ROOT / "outputs/altcoin_hourly_downloads.csv")
    if not newer.status.eq("verified").all() or newer.duplicated(["symbol", "month"]).any():
        raise ValueError("Incomplete outside-sample hourly manifest")
    rows = pd.concat([old.loc[old.symbol.isin(symbols), ["symbol", "month", "status", "sha256"]],
                      newer.loc[:, ["symbol", "month", "status", "sha256"]]], ignore_index=True)
    frames = []
    for row in rows.itertuples(index=False):
        if row.status not in ("parsed", "verified"):
            raise ValueError("Unverified outside-sample archive")
        folder = (ROOT / "data/historical_universe/klines" if row.status == "parsed"
                  else ROOT / "data/altcoin_hourly/klines")
        path = folder / f"{row.symbol}-1h-{row.month}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Changed source: {path.name}")
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"Invalid ZIP: {path.name}")
            frame = pd.read_csv(archive.open(names[0]),
                                usecols=["open_time", "open", "high", "low", "close", "quote_volume"])
        frame.index = pd.to_datetime(frame.open_time, unit="ms", utc=True)
        frame.index.name = "timestamp"
        frame = frame.drop(columns="open_time")
        frame["symbol"] = row.symbol
        frames.append(frame)
    result = pd.concat(frames).sort_index()
    if result.reset_index().duplicated(["timestamp", "symbol"]).any():
        raise ValueError("Duplicate outside-sample hourly bars")
    return result, len(rows)


def main():
    config = json.loads((ROOT / "config/altcoin_case_study.json").read_text())
    fixed = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    outside = config["symbols"]
    if set(fixed) & set(outside):
        raise ValueError("Case sample overlaps original fixed50")
    raw_fixed = load_kind("klines", "2023-01", "2026-11")
    raw_outside, outside_archives = load_outside(outside)
    raw = pd.concat([raw_fixed[["symbol", "open", "high", "low", "close", "quote_volume"]],
                     raw_outside])
    grid = pd.date_range("2023-01-01", "2026-11-30 23:00", freq="h", tz="UTC")
    columns = fixed + outside
    def wide(field):
        return raw.pivot(columns="symbol", values=field).reindex(index=grid, columns=columns)
    close, op, hi, lo, quote = (wide(field) for field in
                                ["close", "open", "high", "low", "quote_volume"])
    hourly = close.pct_change(fill_method=None)
    prior_vol = hourly.shift(1).rolling(168, min_periods=168).std()
    trend = close.shift(1) / close.shift(25) - 1
    direction = np.sign(trend)
    volume_multiple = quote / quote.shift(1).rolling(24, min_periods=24).median().replace(0, np.nan)
    strong = trend.abs() >= prior_vol * np.sqrt(24)
    shock = strong & (direction * hourly <= -2.5 * prior_vol) & volume_multiple.ge(2)
    prior_24h_low = lo.shift(1).rolling(24, min_periods=24).min()
    sweep_reclaim = lo.lt(prior_24h_low) & close.gt(prior_24h_low)
    close_location = (close - lo) / (hi - lo).replace(0, np.nan)
    prior_30d_runup = close.shift(1) / close.shift(1).rolling(720, min_periods=720).min() - 1
    forward = op.shift(-25) / op.shift(-1) - 1
    btc_prior = close.BTCUSDT.shift(1) / close.BTCUSDT.shift(25) - 1
    btc_forward = forward.BTCUSDT
    rows = []
    for symbol in columns:
        sign = direction[symbol]
        base = pd.DataFrame({"event_time": grid, "prior_vol": prior_vol[symbol].to_numpy(),
            "trend_strength": trend[symbol].abs().to_numpy(),
            "btc_prior_return": btc_prior.to_numpy(),
            "forward": (sign * forward[symbol]).to_numpy(),
            "btc_forward": (sign * btc_forward).to_numpy()})
        base["month"] = base.event_time.dt.strftime("%Y-%m")
        control = base.loc[strong[symbol].fillna(False).to_numpy() &
                           volume_multiple[symbol].ge(2).to_numpy() &
                           ~shock[symbol].fillna(False).to_numpy()].copy()
        control["direction"] = np.where(sign.reindex(control.event_time).to_numpy() > 0,
                                         "uptrend_dip", "downtrend_spike")
        shock_hours = grid[shock[symbol].fillna(False).to_numpy()].as_unit("ns").asi8
        if len(shock_hours) and len(control):
            t = pd.DatetimeIndex(control.event_time).as_unit("ns").asi8
            j = np.searchsorted(shock_hours, t)
            left = np.where(j > 0, t - shock_hours[np.maximum(j - 1, 0)], np.iinfo(np.int64).max)
            right = np.where(j < len(shock_hours),
                             shock_hours[np.minimum(j, len(shock_hours) - 1)] - t,
                             np.iinfo(np.int64).max)
            control = control.loc[np.minimum(left, right) > pd.Timedelta(hours=24).value]
        last = pd.Timestamp("2000-01-01", tz="UTC")
        for event_time in grid[shock[symbol].fillna(False).to_numpy()]:
            if event_time - last < pd.Timedelta(hours=24):
                continue
            last = event_time
            if event_time.year < 2024:
                continue
            source = base.loc[base.event_time == event_time]
            if source.empty or not np.isfinite(source.forward.iloc[0]):
                continue
            event = source.iloc[0]
            event_direction = "uptrend_dip" if sign.at[event_time] > 0 else "downtrend_spike"
            pool = control.loc[(control.month == event.month) &
                               (control.direction == event_direction)]
            control_mean, idio_control, n, distance = nearest_control(event, pool)
            excess = event.forward - control_mean
            market_excess = event.forward - event.btc_forward - idio_control
            rows.append({"symbol": symbol, "cohort": "fixed50" if symbol in fixed else "outside26",
                "event_time": event_time, "year": event_time.year, "direction": event_direction,
                "forward": event.forward, "control": control_mean, "excess": excess,
                "btc_adjusted_excess": market_excess, "matches": n,
                "match_distance": distance,
                "shock_sigma": float(abs(hourly.at[event_time, symbol]) /
                                     prior_vol.at[event_time, symbol]),
                "shock_return": float(hourly.at[event_time, symbol]),
                "volume_multiple": float(volume_multiple.at[event_time, symbol]),
                "event_quote_volume": float(quote.at[event_time, symbol]),
                "close_location": float(close_location.at[event_time, symbol]),
                "lower_wick_ratio": (
                    float((min(op.at[event_time, symbol], close.at[event_time, symbol]) -
                            lo.at[event_time, symbol]) /
                          (hi.at[event_time, symbol] - lo.at[event_time, symbol]))
                    if hi.at[event_time, symbol] > lo.at[event_time, symbol] else np.nan
                ),
                "sweep_reclaim": bool(sweep_reclaim.at[event_time, symbol]),
                "prior_30d_runup": float(prior_30d_runup.at[event_time, symbol]),
                "relative_strength_24h": float(trend.at[event_time, symbol] -
                                                 btc_prior.at[event_time]),
                "btc_prior_24h": float(btc_prior.at[event_time])})
    events = pd.DataFrame(rows)
    events.to_csv(ROOT / "outputs/rebound_expansion_events.csv.gz", index=False, compression="gzip")
    summary = []
    for (cohort, year, event_direction), group in events.groupby(["cohort", "year", "direction"]):
        matched = group.dropna(subset=["excess"])
        if matched.empty:
            continue
        low, high = block_interval(matched.event_time, matched.excess, year)
        idio = matched.loc[matched.symbol != "BTCUSDT"]
        idio_low, idio_high = block_interval(idio.event_time, idio.btc_adjusted_excess, year)
        summary.append({"cohort": cohort, "year": year, "direction": event_direction,
            "events": len(group), "matched_events": len(matched), "symbols": matched.symbol.nunique(),
            "mean_forward": matched.forward.mean(), "mean_control": matched.control.mean(),
            "mean_excess": matched.excess.mean(), "block14_low": low, "block14_high": high,
            "btc_adjusted_excess": idio.btc_adjusted_excess.mean(),
            "btc_adjusted_block14_low": idio_low, "btc_adjusted_block14_high": idio_high,
            "median_match_distance": matched.match_distance.median()})
    table = pd.DataFrame(summary)
    table.to_csv(ROOT / "docs/results/rebound_expansion_summary.csv", index=False)
    protocol = {"status": "completed", "source": "verified Binance 1h USD-M futures klines",
        "period": "2024-01 through 2026-11", "fixed_symbols": len(fixed),
        "outside_case_symbols": len(outside), "outside_archives_rehashed": outside_archives,
        "event": "unchanged prior24h trend, prior168h hourly sigma, adverse 2.5sigma hour, >=2x prior24h median quote volume, 24h per-symbol cooldown; next-open to 24h-later open",
        "control": "same coin/month/trend direction, strong prior trend and >=2x volume, no adverse shock, >24h from any shock; five nearest on prior volatility, trend magnitude and BTC prior24h return",
        "inference": "14-calendar-day block bootstrap 2000 draws per year/cohort/direction",
        "warning": "All years and outside26 cases are reused or retrospectively selected; no untouched holdout, liquidation labels, funding, fees or executable fills. BTC-adjusted result assumes unit beta."}
    (ROOT / "docs/results/rebound_expansion_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

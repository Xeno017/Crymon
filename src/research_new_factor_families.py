"""Finite, mechanism-led factor expansion on reused 2023–2024 history."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_factors import load_cached_archives
from crypto_alpha.research import _newey_west_tstat
from search_factors import metrics, simulate
from search_orderflow import bootstrap_mean_interval

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "results"
SPLITS = [("development", "2023-02-01", "2024-06-29"),
          ("validation", "2024-07-01", "2024-12-29")]


def factor_set(raw: pd.DataFrame):
    fields = ["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"]
    wide = {field: raw.pivot(columns="symbol", values=field).sort_index() for field in fields}
    index = pd.date_range(min(x.index.min() for x in wide.values()),
                          max(x.index.max() for x in wide.values()), freq="h", tz="UTC")
    wide = {name: frame.reindex(index) for name, frame in wide.items()}
    op, hi, lo, close, quote, buy = (wide[k] for k in fields)
    ret = close.pct_change(fill_method=None)
    log_quote = np.log(quote.where(quote > 0))
    pressure = 2 * buy / quote.replace(0, np.nan) - 1
    wick = ((np.minimum(op, close) - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)
    rv24 = ret.rolling(24, min_periods=20).std()
    rv168 = ret.rolling(168, min_periods=140).std()
    signals = {
        # Candidate return factors: distinct price rejection, drawdown, attention and flow confirmation.
        "lower_wick_rejection_24h": wick.rolling(24, min_periods=20).mean(),
        "drawdown_from_7d_high": close.rolling(168, min_periods=140).max() / close - 1,
        "attention_weighted_momentum_24h": (
            np.log(close / close.shift(24)) *
            (log_quote.rolling(24, min_periods=20).mean() -
             log_quote.shift(24).rolling(168, min_periods=140).mean())
        ),
        "taker_confirmed_momentum_24h": (
            np.log(close / close.shift(24)) * pressure.rolling(24, min_periods=20).mean()
        ),
        "failed_breakdown_24h": (((lo < lo.shift(1).rolling(24, min_periods=20).min()) &
                                   (close > lo.shift(1).rolling(24, min_periods=20).min())).astype(float)
                                  .where(lo.shift(1).rolling(24, min_periods=20).min().notna())),
        "selling_absorption": ((-pressure / 2).clip(lower=0) * wick *
                                ((log_quote - log_quote.rolling(24, min_periods=20).mean()) /
                                 log_quote.rolling(24, min_periods=20).std().replace(0, np.nan)).clip(lower=0)),
        # A risk forecast only: explicitly not assigned a long/short direction.
        "short_long_volatility_ratio_24h_7d": rv24 / rv168.replace(0, np.nan),
    }
    liquidity = quote.rolling(168, min_periods=140).mean()
    return signals, op, close, liquidity


def daily_rank_ic(signal: pd.DataFrame, target: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    valid = mask & signal.notna() & target.notna()
    xr, yr = signal.where(valid).rank(axis=1), target.where(valid).rank(axis=1)
    result = xr.corrwith(yr, axis=1)
    return result.where(valid.sum(axis=1) >= 5).dropna()


def daily_quantile_spread(signal: pd.DataFrame, target: pd.DataFrame,
                          mask: pd.DataFrame) -> pd.Series:
    valid = mask & signal.notna() & target.notna()
    ranks = signal.where(valid).rank(axis=1, pct=True)
    top = target.where(valid & ranks.ge(.8)).mean(axis=1)
    bottom = target.where(valid & ranks.le(.2)).mean(axis=1)
    return (top - bottom).dropna()


def run() -> pd.DataFrame:
    raw = load_cached_archives(ROOT / "data")
    raw = raw.loc[raw.index < "2025-01-01"]
    signals, opens, close, liquidity = factor_set(raw)
    times = close.index[close.index.hour == 0]
    forward = (opens.shift(-25) / opens.shift(-1)).sub(1).loc[times]
    absolute_forward = forward.abs()
    eligible = liquidity.rank(axis=1, ascending=False, method="first").le(15).loc[times]
    coverage = eligible.sum(axis=1)
    if coverage.median() < 10:
        raise ValueError("Too few assets in the common historical cross-section")

    rows = []
    for name, hourly in signals.items():
        daily = hourly.loc[times]
        if name == "short_long_volatility_ratio_24h_7d":
            for split, start, end in SPLITS:
                period = (times >= start) & (times <= end)
                ic = daily_rank_ic(daily.loc[period], absolute_forward.loc[period],
                                   eligible.loc[period])
                ci = bootstrap_mean_interval(ic) if len(ic) >= 30 else (np.nan, np.nan)
                rows.append({"factor": name, "family": "risk_forecast_only", "split": split,
                             "days": len(ic), "median_assets": int(coverage.loc[period].median()),
                             "mean_rank_ic": ic.mean(), "ic_nw_t": _newey_west_tstat(ic, 7),
                             "ic_block14_low": ci[0], "ic_block14_high": ci[1],
                             "top_minus_bottom_abs_move": daily_quantile_spread(
                                 daily.loc[period], absolute_forward.loc[period],
                                 eligible.loc[period]).mean(),
                             "top_minus_bottom_return": np.nan,
                             "return_10bps": np.nan, "return_30bps": np.nan,
                             "sharpe_10bps": np.nan, "max_drawdown_10bps": np.nan,
                             "mean_turnover": np.nan, "nw_t_10bps": np.nan,
                             "decision": "risk forecast diagnostic; no directional portfolio"})
            continue
        for split, start, end in SPLITS:
            period = (times >= start) & (times <= end)
            signal = daily.loc[period]
            target = forward.loc[period]
            eligible_period = eligible.loc[period]
            ic = daily_rank_ic(signal, target, eligible_period)
            spread = daily_quantile_spread(signal, target, eligible_period)
            ci = bootstrap_mean_interval(ic) if len(ic) >= 30 else (np.nan, np.nan)
            qci = bootstrap_mean_interval(spread) if len(spread) >= 30 else (np.nan, np.nan)
            result10 = simulate(signal, target, eligible_period, alpha=.25, cost_bps=10)
            result30 = simulate(signal, target, eligible_period, alpha=.25, cost_bps=30)
            m10, m30 = metrics(result10.net), metrics(result30.net)
            rows.append({"factor": name, "family": "directional_candidate", "split": split,
                         "days": len(ic), "median_assets": int(coverage.loc[period].median()),
                         "mean_rank_ic": ic.mean(), "ic_nw_t": _newey_west_tstat(ic, 7),
                         "ic_block14_low": ci[0], "ic_block14_high": ci[1],
                         "top_minus_bottom_abs_move": np.nan,
                         "top_minus_bottom_return": spread.mean(),
                         "spread_block14_low": qci[0], "spread_block14_high": qci[1],
                         "return_10bps": m10["total_return"],
                         "return_30bps": m30["total_return"],
                         "sharpe_10bps": m10["sharpe"],
                         "max_drawdown_10bps": m10["max_drawdown"],
                         "mean_turnover": result10.turnover.mean(),
                         "nw_t_10bps": m10["nw_t"],
                         "decision": "exploratory; reused validation; omit funding/borrow/impact"})

    result = pd.DataFrame(rows)
    result["positive_ic"] = result.mean_rank_ic > 0
    result["cost_resilient"] = result.return_30bps > 0
    result["p_one_sided_approx"] = result.ic_nw_t.map(
        lambda value: 0.5 * math.erfc(value / np.sqrt(2)) if np.isfinite(value) else np.nan
    )
    result["bh_q_validation_all_candidates"] = np.nan
    validation = result.loc[result.split.eq("validation") & result.p_one_sided_approx.notna()]
    ordered = validation.p_one_sided_approx.sort_values()
    raw_q = ordered.to_numpy() * len(ordered) / np.arange(1, len(ordered) + 1)
    q_values = np.minimum.accumulate(raw_q[::-1])[::-1].clip(0, 1)
    result.loc[ordered.index, "bh_q_validation_all_candidates"] = q_values
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / "new_factor_families.csv", index=False)
    protocol = {
        "status": "completed", "sample": "verified local Binance USD-M 1h archive cache",
        "period": "2023-02 through 2024-12 only; 2025+ excluded",
        "assets": int(raw.symbol.nunique()), "bars": len(raw),
        "universe": "top 15 by trailing 7-day mean quote turnover at each daily UTC decision",
        "decision_time": "completed UTC00 close; open at UTC01; exit open at UTC25",
        "candidate_factors": list(signals),
        "mechanisms": {
            "lower_wick_rejection_24h": "mean hourly lower-wick share; potential rejection/absorption",
            "drawdown_from_7d_high": "distance below trailing 7-day high; short-horizon recovery hypothesis",
            "attention_weighted_momentum_24h": "24h log return multiplied by recent-vs-prior 7d log-turnover surprise",
            "taker_confirmed_momentum_24h": "24h log return multiplied by 24h aggressive-buy imbalance",
            "failed_breakdown_24h": "current low breaks prior rolling 24h low but bar closes back above it",
            "selling_absorption": "excess aggressive selling times lower wick times positive log-turnover surprise",
        "short_long_volatility_ratio_24h_7d": "24h realized volatility divided by trailing 7d realized volatility; larger values mean volatility expansion, magnitude forecast only",
        },
        "portfolio": "daily cross-sectional centered rank; 25% adjustment; gross <=1; 10/30bps one-way costs; terminal liquidation; no funding/borrow/impact",
        "inference": "7-day Newey-West t and 14-calendar-day circular bootstrap; approximate BH adjustment across candidates in reused validation, not across prior studies",
        "limitations": "fixed surviving asset histories; daily overlapping inputs; repeatedly inspected development/validation; no independent holdout; results are exploratory, not approved alpha",
    }
    hashed_rows = pd.util.hash_pandas_object(
        raw.sort_index()[["symbol", "open", "close", "quote_volume"]], index=True
    ).to_numpy().tobytes()
    protocol["panel_row_fingerprint"] = hashlib.sha256(hashed_rows).hexdigest()
    (OUTPUT / "new_factor_families_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(run().to_string(index=False), flush=True)

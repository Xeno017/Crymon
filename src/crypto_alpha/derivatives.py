"""Perpetual research accounting with separate funding cash flows."""
from __future__ import annotations

import numpy as np
import pandas as pd


def find_funding_gaps(events):
    """Flag event gaps inconsistent with both adjacent declared intervals.

    An exchange may legitimately change settlement frequency, so the larger
    neighboring interval is used. A flagged gap requires source verification;
    it must not automatically become an assumed zero payment.
    """
    events = events.sort_index()
    actual = events.index.to_series().diff() / pd.Timedelta(hours=1)
    previous_interval = events.funding_interval_hours.shift(1)
    expected = pd.concat([previous_interval, events.funding_interval_hours], axis=1).max(axis=1)
    flagged = actual > expected + 1 / 60
    return pd.DataFrame({"gap_end": events.index[flagged],
                         "gap_hours": actual.loc[flagged].to_numpy(),
                         "expected_hours": expected.loc[flagged].to_numpy()})


def require_funding_complete(events):
    gaps = find_funding_gaps(events)
    if len(gaps):
        raise ValueError(f"Unverified funding gaps: {gaps.to_dict(orient='records')}")


def simulate_perpetual(signal, price_returns, funding_long_returns, eligible,
                       alpha=0.25, cost_bps=10, details=False,
                       funding_low=None, funding_high=None, asset_cap=None):
    """Funding is cash paid per unit of entry notional, not reinvested units.

    Futures units are fixed between daily rebalances. funding_long_returns is
    negative when longs pay. Drift uses PRICE return only, while NAV includes
    funding and fees. Terminal liquidation is charged at exit notional.
    """
    ranks = signal.where(eligible).rank(axis=1, pct=True)
    if asset_cap is not None and not 0 < asset_cap <= 1:
        raise ValueError("asset_cap must be in (0,1]")
    centered = ranks.sub(ranks.mean(axis=1), axis=0).fillna(0)
    targets = centered.div(centered.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    prev = np.zeros(len(signal.columns))
    rows, holdings = [], []
    for i, t in enumerate(signal.index):
        allowed = eligible.iloc[i].to_numpy() & signal.iloc[i].notna().to_numpy()
        w = (1 - alpha) * prev + alpha * targets.iloc[i].to_numpy()
        w[~allowed] = 0
        if allowed.sum():
            w[allowed] -= w.sum() / allowed.sum()
        w /= max(1, np.abs(w).sum())
        if asset_cap is not None:
            w = np.clip(w, -asset_cap, asset_cap)
            long_sum = w[w > 0].sum()
            short_sum = -w[w < 0].sum()
            balanced = min(long_sum, short_sum)
            if balanced <= 0:
                w[:] = 0
            else:
                w[w > 0] *= balanced / long_sum
                w[w < 0] *= balanced / short_sum
        r = price_returns.iloc[i].to_numpy()
        f = funding_long_returns.iloc[i].to_numpy()
        if (funding_low is None) != (funding_high is None):
            raise ValueError("Both funding bounds are required")
        if funding_low is not None:
            # Worst cash flow for the actual position sign, not just for longs.
            f = np.where(w >= 0, funding_low.iloc[i].to_numpy(), funding_high.iloc[i].to_numpy())
        held = np.abs(w) > 1e-12
        if np.any(held & (~np.isfinite(r) | ~np.isfinite(f))):
            raise ValueError(f"Missing held price or funding at {t}")
        r, f = np.nan_to_num(r), np.nan_to_num(f)
        trade_weights = w - prev
        turnover = np.abs(trade_weights).sum()
        price = float(w @ r)
        funding = float(w @ f)
        cost = turnover * cost_bps / 1e4
        if i == len(signal) - 1:
            cost += np.abs(w * (1 + r)).sum() * cost_bps / 1e4
        net = price + funding - cost
        if 1 + net <= 0:
            raise ValueError("Insolvent portfolio")
        prev = w * (1 + r) / (1 + net)
        rows.append((t, price, funding, cost, net, turnover, np.abs(w).sum()))
        if details:
            holdings.append(pd.DataFrame({"timestamp": t, "symbol": signal.columns,
                "weight": w, "price_contribution": w * r, "funding_contribution": w * f}))
            holdings[-1]["trade_weight"] = trade_weights
    result = pd.DataFrame(rows, columns=["timestamp", "price", "funding", "cost", "net",
                                         "turnover", "exposure"]).set_index("timestamp")
    return (result, pd.concat(holdings, ignore_index=True)) if details else result


def funding_cashflows(events, mark_open, entry_open, signal_times, entry_hour=1):
    """Cash flow to one long futures unit, divided by its entry price.

    Daily entry at 01:00 UTC, exit next day 01:00 UTC. Millisecond event
    timestamps assign events to [entry, exit). Hourly mark opens approximate
    event mark prices, with this approximation explicitly reported.
    """
    events = events.sort_index()
    days = (events.index - pd.Timedelta(hours=entry_hour)).floor("D")
    # Event-day returns are undefined if the contract has no entry price.
    # Do not require an event mark for an interval where no position can exist.
    valid_day = entry_open.reindex(days).notna().to_numpy()
    events, days = events.loc[valid_day], days[valid_day]
    marks = mark_open.reindex(events.index.floor("h")).to_numpy()
    cash = pd.Series(-events.last_funding_rate.to_numpy() * marks, index=days)
    sums = cash.groupby(level=0).sum(min_count=1).reindex(signal_times)
    # Do not silently interpret unobserved payment days as zero.
    if not np.isfinite(marks).all():
        raise ValueError("Missing mark-price proxy at funding event")
    return sums / entry_open.reindex(signal_times)


def funding_cashflow_bounds(events, mark_low, mark_high, entry_open, signal_times, entry_hour=1):
    """Interval containing funding cash flow under the event-hour mark range.

    The extrema are conservative and use realized data only for evaluating
    payment uncertainty, never as a trading signal.
    """
    days = (events.index - pd.Timedelta(hours=entry_hour)).floor("D")
    valid = entry_open.reindex(days).notna().to_numpy()
    events, days = events.loc[valid], days[valid]
    lo = mark_low.reindex(events.index.floor("h")).to_numpy()
    hi = mark_high.reindex(events.index.floor("h")).to_numpy()
    if not np.isfinite(lo + hi).all() or np.any(lo > hi):
        raise ValueError("Missing or invalid event mark bounds")
    rates = events.last_funding_rate.to_numpy()
    a, b = -rates * lo, -rates * hi
    lower = pd.Series(np.minimum(a, b), index=days).groupby(level=0).sum(min_count=1)
    upper = pd.Series(np.maximum(a, b), index=days).groupby(level=0).sum(min_count=1)
    return (lower.reindex(signal_times) / entry_open.reindex(signal_times),
            upper.reindex(signal_times) / entry_open.reindex(signal_times))

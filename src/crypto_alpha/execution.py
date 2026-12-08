"""Hourly paper-execution ledger for linear USDT perpetuals.

No orders leave this process. Orders are sized at bar open using only the
previous completed bar's liquidity. Fills use an explicit bar-VWAP proxy,
limited by realized bar liquidity, and are booked at bar close. Funding events
inside that bar apply to pre-fill units. This is a declared bar approximation,
not an order-book simulator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ReplayResult:
    ledger: pd.DataFrame
    fills: pd.DataFrame
    orders: pd.DataFrame
    residual_units: pd.Series


def hourly_replay(opens, closes, base_volume, quote_volume, funding_cash_per_unit,
                  daily_scores, daily_eligible, start, liquidation_start,
                  initial_capital=100_000.0, participation=0.01, fee_bps=10.0,
                  alpha=0.25, spread_bps=0.0, impact_eta=0.0):
    """Target quantities persist until filled, replaced, or liquidated.

    Price/funding P&L is cash. Quantities only change when a fill occurs.
    Portfolio neutrality and gross=1 are TARGETS, not promises when orders
    cannot fill. Residual holdings at data end remain open and are disclosed.
    """
    if initial_capital <= 0 or fee_bps < 0 or not 0 < alpha <= 1:
        raise ValueError("Invalid capital, fee or adjustment")
    if not np.isfinite(spread_bps) or spread_bps < 0:
        raise ValueError("spread_bps must be finite and nonnegative")
    if not np.isfinite(impact_eta) or impact_eta < 0:
        raise ValueError("impact_eta must be finite and nonnegative")
    if participation is not None and not 0 < participation <= 1:
        raise ValueError("participation must be in (0,1] or None")
    reference_index, columns = opens.index, opens.columns
    for frame in [closes, base_volume, quote_volume, funding_cash_per_unit]:
        if not frame.index.equals(reference_index) or not frame.columns.equals(columns):
            raise ValueError("Hourly inputs must share identical axes")
    if not daily_scores.columns.equals(columns) or not daily_eligible.columns.equals(columns):
        raise ValueError("Daily symbol axes differ")
    start, liquidation_start = pd.Timestamp(start), pd.Timestamp(liquidation_start)
    score_rows = {t: i for i, t in enumerate(daily_scores.index)}
    op, cl, bv, qv, fc = [f.to_numpy(dtype=float) for f in
                          (opens, closes, base_volume, quote_volume, funding_cash_per_unit)]
    q = np.zeros(len(columns))
    target = np.zeros(len(columns))
    equity = float(initial_capital)
    previous_close = None
    order_time = None
    liquidating = False
    rows, fill_rows, order_rows = [], [], []
    for i, t in enumerate(reference_index):
        if t < start:
            continue
        held = np.abs(q) > 1e-12
        if np.any(held & (~np.isfinite(op[i]) | ~np.isfinite(cl[i]) | ~np.isfinite(fc[i]))):
            names = list(columns[held & (~np.isfinite(op[i]) | ~np.isfinite(cl[i]) | ~np.isfinite(fc[i]))])
            raise ValueError(f"Missing held market data at {t}: {names}")
        p_open, p_close = np.nan_to_num(op[i]), np.nan_to_num(cl[i])
        equity_before = equity
        gap = 0.0 if previous_close is None else float(q @ (p_open - previous_close))
        equity += gap
        if equity <= 0:
            raise ValueError(f"Insolvent at {t}")
        decision_day = t.floor("D")
        refresh = t.hour == 1 and decision_day in score_rows
        if t >= liquidation_start and not liquidating:
            cancelled = float(np.abs(target - q) @ p_open)
            target[:] = 0
            liquidating = True
            order_time = t
            order_rows.append((t, "liquidation", float(np.abs(q) @ p_open), cancelled))
        elif refresh and not liquidating:
            j = score_rows[decision_day]
            score = daily_scores.iloc[j]
            allowed = daily_eligible.iloc[j].to_numpy(dtype=bool) & score.notna().to_numpy()
            ranked = score.where(allowed).rank(pct=True)
            centered = (ranked - ranked.mean()).fillna(0).to_numpy()
            norm = np.abs(centered).sum()
            desired_weight = centered / norm if norm > 0 else centered
            current_weight = q * p_open / equity
            w = (1 - alpha) * current_weight + alpha * desired_weight
            w[~allowed] = 0
            if allowed.sum():
                w[allowed] -= w.sum() / allowed.sum()
            w /= max(1.0, np.abs(w).sum())
            cancelled = float(np.abs(target - q) @ p_open)
            target = np.divide(w * equity, p_open, out=np.zeros_like(w), where=p_open > 0)
            order_time = t
            order_rows.append((t, "refresh", float(np.abs(target - q) @ p_open), cancelled))

        pending = target - q
        tradable = np.isfinite(op[i] + cl[i] + bv[i] + qv[i]) & (op[i] > 0) & (bv[i] > 0) & (qv[i] > 0)
        vwap = np.divide(qv[i], bv[i], out=np.zeros(len(columns)), where=tradable)
        volume_limit = np.full(len(columns), np.inf)
        if participation is not None:
            prior_quote = (np.where(np.isfinite(qv[i - 1]) & (qv[i - 1] > 0), qv[i - 1], 0)
                           if i > 0 else np.zeros(len(columns)))
            # Submission uses only observable past quote volume. Realized-bar
            # volume determines fills, not the signal or submitted quantity.
            submitted_limit = np.divide(participation * prior_quote, p_open,
                                         out=np.zeros(len(columns)), where=p_open > 0)
            realized_limit = np.divide(participation * qv[i], vwap,
                                        out=np.zeros(len(columns)), where=tradable)
            volume_limit = np.minimum(submitted_limit, realized_limit)
        fill = np.sign(pending) * np.minimum(np.abs(pending), volume_limit)
        fill[~tradable] = 0
        # Stress scenario only: the prior completed bar supplies volatility.
        prior_sigma = np.zeros(len(columns))
        if i > 0:
            prior_valid = (op[i - 1] > 0) & (cl[i - 1] > 0)
            prior_sigma[prior_valid] = np.abs(np.log(cl[i - 1, prior_valid] /
                                                     op[i - 1, prior_valid]))
        participation_realized = np.divide(np.abs(fill) * vwap, qv[i],
                                           out=np.zeros(len(columns)), where=tradable)
        adverse_bps = spread_bps / 2 + (impact_eta * prior_sigma *
                                         np.sqrt(participation_realized) * 10_000)
        execution_price = vwap * (1 + np.sign(fill) * adverse_bps / 10_000)
        if np.any((np.abs(fill) > 1e-12) & (execution_price <= 0)):
            raise ValueError(f"Nonpositive execution price at {t}")
        before_q = q.copy()
        funding = float(before_q @ np.nan_to_num(fc[i]))
        inside_price = float(before_q @ (p_close - p_open))
        fill_mark = float(fill @ (p_close - vwap))
        slippage = float(np.abs(fill) @ (vwap * adverse_bps / 10_000))
        notional = np.abs(fill) * execution_price
        fee = float(notional.sum() * fee_bps / 10_000)
        q += fill
        equity += funding + inside_price + fill_mark - fee - slippage
        if equity <= 0:
            raise ValueError(f"Insolvent at bar close {t}")
        price_pnl = gap + inside_price + fill_mark
        if not np.isclose(equity - equity_before, price_pnl + funding - fee - slippage,
                          atol=1e-7):
            raise AssertionError("Cash ledger does not reconcile")
        previous_close = p_close.copy()
        gross = float(np.abs(q) @ p_close / equity)
        net = float(q @ p_close / equity)
        remaining = float(np.abs(target - q) @ p_close)
        traded = np.abs(fill) > 1e-12
        for k in np.flatnonzero(traded):
            fill_rows.append((t + pd.Timedelta(hours=1), order_time, columns[k],
                fill[k], execution_price[k], notional[k], participation_realized[k],
                adverse_bps[k],
                (t + pd.Timedelta(hours=1) - order_time) / pd.Timedelta(hours=1)))
        rows.append((t + pd.Timedelta(hours=1), equity, price_pnl, funding, fee, slippage,
                     equity / equity_before - 1, gross, net, remaining, liquidating))
        if liquidating and np.abs(q).max() < 1e-12:
            break
    ledger = pd.DataFrame(rows, columns=["timestamp", "equity", "price_pnl", "funding_pnl", "fee", "slippage",
        "return", "gross", "net", "pending_notional", "liquidating"]).set_index("timestamp")
    fills = pd.DataFrame(fill_rows, columns=["timestamp", "order_time", "symbol", "quantity", "price",
                                            "notional", "bar_participation", "adverse_bps", "delay_hours"])
    orders = pd.DataFrame(order_rows, columns=["timestamp", "type", "requested_notional", "cancelled_notional"])
    return ReplayResult(ledger, fills, orders, pd.Series(q, index=columns, name="units"))

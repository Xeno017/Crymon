"""Vintage-level exposure accounting with netted orders and adverse missing-data reserves."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from net_alpha_data import CACHE
from net_alpha_features import CFG

COST = CFG["cost"]


def lag(x, k):
    if k == 0:
        return x
    y = np.zeros_like(x)
    y[k:] = x[:-k]
    return y


def ingredients(f):
    # Cross-sectional ranks use only the active roster for that decision.
    names = ["r3", "r7", "r28", "flow7", "change7", "activity", "peak", "asym", "vol14",
             "positive", "weak", "efficiency", "logliq", "count_growth", "size_growth", "shock_volume"]
    def ranks(z):
        return z.groupby(f.day).rank(pct=True)-.5
    r = ranks(f[names])
    trend = ranks(f.r28-f.r3)
    return pd.DataFrame(dict(
        reversal=-r.r3, trend=trend, flow=r.flow7, absorption=r.change7-r.flow7,
        exhaustion=r.shock_volume-r.r3, decay=-r.activity, lottery=-r.peak,
        jumpfade=r.r7-r.asym, lowrisk=-r.vol14, consistency=r.positive-r.r28,
        resilience=r.weak, impact=r.efficiency, liquidity=r.logliq,
        crowded=-r.flow7-r.count_growth, drought=r.size_growth-r.activity,
        selloff=trend-r.r3))


def book_weights(score, min_names=25, fraction=.2):
    frame = pd.DataFrame(score)
    n = frame.count(axis=1).to_numpy()[:, None]
    k = np.where(n >= min_names, np.floor(n*fraction), 0)
    order = frame.rank(axis=1, method="first").to_numpy()
    return (np.where(order > n-k, .5, 0) - np.where(order <= k, .5, 0)) / np.maximum(k, 1)


@dataclass
class Market:
    days: pd.DatetimeIndex
    symbols: list
    price: np.ndarray
    end: np.ndarray
    cash: np.ndarray
    late_cash: np.ndarray
    broken: np.ndarray
    sigma: np.ndarray
    hourly: np.ndarray
    beta: np.ndarray

    def shape(self):
        return self.price.shape


def panels(proxy=False):
    signals = pd.read_parquet(CACHE/"signals.parquet")
    trades = pd.read_parquet(CACHE/("execution_proxy.parquet" if proxy else "execution.parquet"))
    return signals, trades


def market(signals, trades, cohort, year, clock=1, floor=1e7, exclude=(), min_age=None):
    a = pd.Timestamp(f"{year}-01-01", tz="UTC")
    b = pd.Timestamp(f"{year}-11-30" if year == 2026 else f"{year}-12-31", tz="UTC")
    if year == 2023:
        a = pd.Timestamp("2023-04-01", tz="UTC")
    days = pd.date_range(a, b, freq="D")
    pool = signals[signals.day.between(a, b)]
    if cohort != "all":
        pool = pool[pool.cohort == cohort]
    pool = pool[~pool.symbol.isin(exclude)]
    symbols = sorted(pool.symbol.unique())
    active = pool[pool.eligible & pool.volume28.ge(floor)].sort_values(["day", "symbol"])
    if min_age is not None:
        active = active[active.age >= min_age]
    quotes = trades[(trades.lag == clock) & trades.day.between(a, b) & trades.symbol.isin(symbols)]
    def wide(frame, key):
        return frame.pivot(index="day", columns="symbol", values=key).reindex(
            index=days, columns=symbols).to_numpy(dtype=float)
    panel = Market(days, symbols, wide(quotes, "px"), wide(quotes, "end"),
                   wide(quotes, "cash"), wide(quotes, "late_cash"),
                   wide(quotes, "inactive") != 0, wide(pool, "vol14"), wide(pool, "volume_hour"),
                   wide(pool, "beta"))
    return panel, active


def spread_frame(m, active, values):
    z = active[["day", "symbol"]].assign(value=values)
    return z.pivot(index="day", columns="symbol", values="value").reindex(
        index=m.days, columns=m.symbols).to_numpy(dtype=float)


def account(m, weights, holding=7, delay=0, fee=COST["fee_bp"], slip=COST["slip_floor_bp"],
            capital=COST["gross_usdt"], funding_reserve=COST["unobserved_funding_bp"],
            gap_loss=COST["unresolved_exit_loss"], late=False, detail=False, strict_gap=False):
    """One independent fixed-notional vintage per day, net entry vs exit orders across sleeves."""
    if len(m.days) <= holding+delay or weights.shape != m.shape() or not np.isfinite(weights).all():
        raise ValueError("Calendar or target mismatch")
    target = lag(weights, delay).copy()/holding
    target[-holding:] = 0.  # only form trades that can finish by the predeclared end of the evaluation
    has_open = np.isfinite(m.price) & (m.price > 0)
    entered = np.where(has_open, target, 0)
    q0 = np.divide(entered, m.price, out=np.zeros_like(entered), where=has_open)
    live, dropped = np.zeros_like(q0), np.zeros_like(q0)
    # Holding an unlevered research sleeve does not require an intra-day fill.
    # Keep the original interruption haircut as a separate sensitivity.
    broken = ~np.isfinite(m.end) | ~has_open
    if strict_gap:
        broken |= m.broken
    q = q0
    for _ in range(holding):
        # The exchange sees the net inventory, including when a price disappears.
        dropped += np.where(broken, q, 0)
        q = np.where(broken, 0., q)
        live += q
        q = lag(q, 1)
    exit_qty = q
    price = np.nan_to_num(m.price)
    net_order = (q0-exit_qty)*price
    # Adverse gap reserve is separate from PnL. At first interruption all live vintages
    # in the instrument stop, with an extra close cost at the last observable open.
    missing_exit = np.abs(dropped)*price
    traded = np.abs(net_order)+missing_exit
    notion = live*price
    funding = m.late_cash if late else m.cash
    missing_cash = np.abs(notion)*~np.isfinite(funding)
    gain = live*np.nan_to_num(m.end-m.price)
    paid = live*np.nan_to_num(funding)
    impact_bp = 1e4*np.nan_to_num(m.sigma, nan=.02)*np.sqrt(
        traded*capital / np.maximum(np.nan_to_num(m.hourly, nan=1e5), 1))
    charges = traded*fee/1e4
    slippage = traded*(slip+COST["impact_scaler"]*impact_bp)/1e4
    allowance = funding_reserve/1e4*missing_cash + gap_loss*missing_exit
    pnl = gain-paid-charges-slippage-allowance
    def total(a):
        return a.sum(axis=1)
    day = pd.DataFrame(dict(net=total(pnl), gross=total(gain), paid=total(paid), fee=total(charges),
                            slip=total(slippage), reserve=total(allowance), turnover=total(traded),
                            gross_exposure=total(np.abs(notion)), signed=total(notion),
                            beta=total(notion*np.nan_to_num(m.beta)), skipped=total(np.abs(target-entered)),
                            opened=total(np.abs(entered)), missing_cash=total(missing_cash),
                            missing_exit=total(missing_exit), intraday_gap=total(np.abs(notion)*m.broken),
                            long_price=total(np.where(live > 0, gain, 0)),
                            short_price=total(np.where(live < 0, gain, 0)),
                            orders=(traded > 1e-12).sum(axis=1)), index=m.days)
    day["stress"] = day.net-day.turnover*.001
    if not np.isfinite(day.to_numpy()).all():
        raise ArithmeticError("Non-finite result")
    if detail:
        return day, dict(pnl=pnl, net_order=net_order, notional=notion, entry=entered, price=gain, paid=paid,
                         fee=charges, slippage=slippage, missing_exit=missing_exit, missing_cash=missing_cash)
    return day


def summarize(d):
    r = d.net
    cumulative = np.r_[0., r.cumsum().to_numpy()]
    m = r.groupby(r.index.strftime("%Y-%m")).sum()
    return dict(days=len(r), active=int((d.gross_exposure > 0).sum()), net=r.sum(),
                ann_mean=r.mean()*365, vol=r.std()*np.sqrt(365),
                sharpe=np.sqrt(365)*r.mean()/r.std() if r.std() > 0 else np.nan,
                drawdown=(cumulative-np.maximum.accumulate(cumulative)).min(),
                months=int((m != 0).sum()), wins=int((m > 0).sum()), worst_month=m.min(),
                worst_day=r.min(), ex_top3=r.sum()-r.nlargest(3).sum(),
                stress=d.stress.sum(), gross=d.gross.sum(), paid=d.paid.sum(),
                fee=d.fee.sum(), slip=d.slip.sum(), reserve=d.reserve.sum(),
                turnover=d.turnover.sum(), exposure=d.gross_exposure.mean(),
                signed=d.signed.mean(), beta=d.beta.mean(), skipped=d.skipped.sum(),
                opened=d.opened.sum(), missing_cash=d.missing_cash.sum(),
                missing_exit=d.missing_exit.sum(), long_price=d.long_price.sum(),
                short_price=d.short_price.sum())

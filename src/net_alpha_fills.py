"""Rebalance positions with minute-by-minute same-direction participation limits."""
import numpy as np
import pandas as pd

from net_alpha_audit import ALL_NAMES, portfolio, source
from net_alpha_data import RESULTS, ROOT
from net_alpha_engine import market, summarize
from net_alpha_minute import load_days


def capacities(m, year):
    source = load_days(m.symbols, year)
    cube = np.zeros((*m.shape(), 30, 4))
    for col, s in enumerate(m.symbols):
        if s not in source:
            continue
        b = source.pop(s)
        t = m.days.get_indexer(b.t.dt.floor("D"))
        minute = b.t.dt.minute.to_numpy()-1
        valid = t >= 0
        cube[t[valid], col, minute[valid]] = b.loc[valid, ["bvol","svol","bq","sq"]].to_numpy()
    return cube


def transact(window, requested, fraction):
    """Return signed quantity change, signed cash cost and proxy VWAP per instrument."""
    side = requested < 0
    vol = np.where(side[:,None], window[:,:,1], window[:,:,0])*fraction
    quote = np.where(side[:,None], window[:,:,3], window[:,:,2])*fraction
    vwap = np.divide(quote, vol, out=np.zeros_like(quote), where=vol > 0)
    room = np.maximum(0., np.abs(requested)[:,None] - (vol.cumsum(axis=1)-vol))
    executed = np.minimum(vol, room)*np.sign(requested[:,None])
    filled, price_times_qty = executed.sum(axis=1), (executed*vwap).sum(axis=1)
    return filled, price_times_qty


def simulate(m, w, cube, capital, minutes=5, participation=.1, minimum=10., hold=7,
             *, cap=None, attribution=None):
    """Optional cap applies to net marked targets, before lot and participation limits."""
    if cap is not None and not 0 < cap <= 1:
        raise ValueError("Invalid name limit")
    target = w.copy()*capital/hold
    target[-hold:] = 0
    inventory = np.zeros(len(m.symbols))
    vintages = np.zeros((hold, len(inventory)))
    rows = []
    for i, t in enumerate(m.days):
        px = m.price[i]
        valid = (px > 0) & np.isfinite(px)
        end = m.end[i]
        if (abs(inventory[~valid]) > 1e-8).any():
            raise ValueError("No opening mark on live position")
        vintages[i % hold] = np.divide(target[i], px, out=np.zeros_like(px), where=valid)
        wanted = vintages.sum(axis=0)
        p = np.nan_to_num(px)
        if cap is not None:
            limit = np.divide(capital*cap, p, out=np.zeros_like(p), where=valid)
            wanted = np.clip(wanted, -limit, limit)
        intended = wanted-inventory
        close = (wanted == 0) | ((wanted*inventory < 0) & (np.abs(wanted*p) < minimum))
        requested = np.where(close, -inventory, np.where(np.abs(intended*p) >= minimum, intended, 0.))
        fills, cash_out = transact(cube[i,:,:minutes], requested, participation)
        inventory += fills
        remaining = requested-fills
        # At the study boundary price any residual at the reference plus 30bp extra.
        forced = np.zeros_like(p)
        if i == len(m.days)-1:
            forced = abs(inventory*p)
            inventory.fill(0.)
        broken = ~np.isfinite(end) | ~valid
        interrupted = np.abs(inventory*p)*broken
        notion = inventory*p
        filled_usd = abs(cash_out)
        traded = filled_usd+forced+interrupted
        fee = traded*.0005
        impact = np.nan_to_num(m.sigma[i], nan=.02)*np.sqrt(
            traded/np.maximum(np.nan_to_num(m.hourly[i], nan=1e5), 1.))
        slip = traded*(.0005+impact)+forced*.003
        drift = cash_out-fills*p
        raw = np.where(broken, 0., inventory*np.nan_to_num(end-p))
        # Fill starts after 01:00. A settlement at the next 01:00 belongs to the old book.
        paid = np.where(broken, 0., inventory*np.nan_to_num(m.late_cash[i]))
        missing_cash = abs(notion)*(~np.isfinite(m.late_cash[i]) & ~broken)
        reserve = .003*missing_cash+.10*interrupted
        pnl = raw-paid-drift-slip-fee-reserve
        if attribution is not None:
            attribution.append(np.stack([pnl, notion, paid, traded, raw])/capital)
        rows.append(dict(day=t, net=pnl.sum()/capital, gross=raw.sum()/capital,
                         paid=paid.sum()/capital, fee=fee.sum()/capital, slip=slip.sum()/capital,
                         drift=drift.sum()/capital, reserve=reserve.sum()/capital,
                         signed=notion.sum()/capital, gross_exposure=abs(notion).sum()/capital,
                         beta=(notion*np.nan_to_num(m.beta[i])).sum()/capital, turnover=traded.sum()/capital,
                         skipped=abs(target[i][~valid]).sum()/capital, opened=abs(target[i][valid]).sum()/capital,
                         missing_cash=missing_cash.sum()/capital, missing_exit=interrupted.sum()/capital,
                         long_price=raw[inventory>0].sum()/capital, short_price=raw[inventory<0].sum()/capital,
                         requested=abs(requested*p).sum()/capital, unfilled=abs(remaining*p).sum()/capital,
                         orders=int((abs(requested*p) > 1e-6).sum()), partial=int((abs(remaining*p) > 1e-6).sum()),
                         forced=forced.sum()/capital, tracking=abs((inventory-wanted)*p).sum()/capital))
        inventory[broken] = 0.
        vintages[:,broken] = 0.
    d = pd.DataFrame(rows).set_index("day")
    d["stress"] = d.net-.001*d.turnover
    if d.isna().any().any() or not np.allclose(inventory, 0.):
        raise ValueError("Unresolved account")
    return d


def main():
    signals, trades = source()
    rows, daily = [], []
    for cohort in ("legacy", "later"):
        for year in (2025, 2026):
            m, f = market(signals, trades, cohort, year)
            cube = capacities(m, year)
            for name in ALL_NAMES:
                _, w = portfolio(m, f, name)
                for capital, duration, fraction in [(10000,5,.1),(10000,30,.1),(10000,5,.01),(100000,5,.1)]:
                    z = simulate(m, w, cube, capital, duration, fraction)
                    key = dict(factor=name, year=year, cohort=cohort, capital=capital,
                               minutes=duration, participation=fraction)
                    daily.append(z.reset_index().assign(**key))
                    rows.append(dict(**key, **summarize(z), drift=z.drift.sum(),
                                     fill_share=1-z.unfilled.sum()/max(z.requested.sum(),1e-9),
                                     orders=z.orders.sum(), partial=z.partial.sum(), forced=z.forced.sum(),
                                     max_exposure=z.gross_exposure.max(), mean_tracking=z.tracking.mean(),
                                     stress30=z.net.sum()-.002*z.turnover.sum()))
            del cube
            print(cohort, year, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS/"fills.csv", index=False)
    table = pd.concat(daily, ignore_index=True)
    table.to_parquet(ROOT/"outputs/net_alpha/all_fill_paths.parquet", compression="zstd", index=False)
    primary = table[(table.capital == 10000) & (table.minutes == 5) & (table.participation == .1)]
    primary.to_csv(RESULTS/"fills_daily.csv.gz", index=False, compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    main()

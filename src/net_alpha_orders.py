"""Stateful residual positions under minimum order and capacity constraints."""
import numpy as np
import pandas as pd

from net_alpha_audit import ALL_NAMES, portfolio, source
from net_alpha_data import RESULTS
from net_alpha_engine import account, market, summarize


def execute(m, w, capital, minimum, cap=.01, holding=7):
    """Orders below minimum accumulate until the target difference qualifies or the signal exits."""
    targets = w.copy()*capital/holding
    targets[-holding:] = 0.
    n = len(m.symbols)
    book = np.zeros(n)
    vintages = np.zeros((holding, n))
    rows = []
    for i, t in enumerate(m.days):
        p = m.price[i]
        end = m.end[i]
        ok = (p > 0) & np.isfinite(p)
        if (np.abs(book[~ok]) > 1e-8).any():
            raise RuntimeError("Position rolled into unknown price")
        q = np.divide(targets[i], p, out=np.zeros_like(book), where=ok)
        vintages[i % holding] = q
        desired = vintages.sum(axis=0)
        px = np.nan_to_num(p)
        delta = (desired-book)*px
        closing = (desired == 0) | ((desired*book < 0) & (np.abs(desired*px) < minimum))
        size = np.where(closing, -book*px, delta)
        below = (~closing) & (np.abs(size) < minimum) & (np.abs(size) > 1e-8)
        allowed = cap * np.maximum(np.nan_to_num(m.hourly[i], nan=1e5), 1)
        # Reduce-only exits are always completed in the price-proxy model, with impact charged.
        fill = np.where(closing, size, np.clip(size, -allowed, allowed))
        clipped = (~closing) & (np.abs(size) > allowed)
        fill = np.where((~closing) & (np.abs(fill) < minimum), 0., fill)
        book += np.divide(fill, p, out=np.zeros_like(book), where=ok)
        book[closing] = 0.
        broken = ~np.isfinite(end) | ~ok
        drop = np.abs(book*px)*broken
        entry = np.abs(book*px)
        traded = np.abs(fill)+drop
        costs = 5e-4*traded
        vol = np.nan_to_num(m.sigma[i], nan=.02)
        slip = traded*(.0005+vol*np.sqrt(traded/np.maximum(np.nan_to_num(m.hourly[i], nan=1e5), 1)))
        gross = np.where(broken, 0, book*np.nan_to_num(end-px))
        paid = np.where(broken, 0, book*np.nan_to_num(m.cash[i]))
        unknown = np.where(~np.isfinite(m.cash[i]) & ~broken, entry, 0.)
        reserve = .1*drop+.003*unknown
        net = gross-paid-costs-slip-reserve
        rows.append(dict(day=t, net=net.sum()/capital, gross=gross.sum()/capital,
                         paid=paid.sum()/capital, fee=costs.sum()/capital, slip=slip.sum()/capital,
                         reserve=reserve.sum()/capital, turnover=traded.sum()/capital,
                         gross_exposure=entry.sum()/capital, signed=(book*px).sum()/capital,
                         beta=(book*px*np.nan_to_num(m.beta[i])).sum()/capital,
                         skipped=np.abs(targets[i][~ok]).sum()/capital,
                         opened=np.abs(q*px).sum()/capital, missing_cash=unknown.sum()/capital,
                         missing_exit=drop.sum()/capital, long_price=gross[book>0].sum()/capital,
                         short_price=gross[book<0].sum()/capital, below=int(below.sum()),
                         clipped=int(clipped.sum()), filled=int((traded>1e-8).sum()),
                         tracking=np.abs((book-desired)*px).sum()/capital))
        book[broken] = 0.
        vintages[:, broken] = 0.
    if not np.allclose(book, 0.):
        raise ValueError("Unclosed position")
    z = pd.DataFrame(rows).set_index("day")
    z["stress"] = z.net-.001*z.turnover
    return z


def main():
    signals, trades = source()
    rows, paths = [], []
    for cohort in ("legacy", "later"):
        for y in (2025, 2026):
            m, f = market(signals, trades, cohort, y)
            for name in ALL_NAMES:
                _, w = portfolio(m, f, name)
                for size in (10000, 100000):
                    for floor in (0, 10, 25):
                        z = execute(m, w, size, floor, cap=1e6 if floor == 0 else .01)
                        if floor == 0:
                            exact = account(m, w, capital=size)
                            np.testing.assert_allclose(z.net, exact.net, atol=1e-10)
                        key = dict(cohort=cohort, year=y, factor=name, capital=size, minimum=floor)
                        rows.append(dict(**key, **summarize(z), below=z.below.sum(), clipped=z.clipped.sum(),
                                         filled=z.filled.sum(), tracking=z.tracking.mean(),
                                         peak_gross=z.gross_exposure.max(), peak_signed=z.signed.abs().max()))
                        if size == 10000 and floor == 10:
                            paths.append(z.reset_index().assign(**key))
    pd.DataFrame(rows).to_csv(RESULTS/"orders.csv", index=False)
    pd.concat(paths).to_csv(RESULTS/"orders_daily.csv.gz", index=False, compression={"method":"gzip","mtime":0})


if __name__ == "__main__":
    main()

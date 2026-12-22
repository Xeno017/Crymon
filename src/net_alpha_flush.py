"""Does open interest add anything beyond price reversal on the same symbols and dates?"""
import numpy as np
import pandas as pd

from net_alpha_data import RESULTS
from net_alpha_engine import account, book_weights, market, panels, spread_frame
from net_alpha_pairs import interval
from net_alpha_screen import positioning, rank_ic


def main():
    signals, trades = panels()
    stats, ledger = [], []
    for cohort, year in [("legacy", 2023), ("legacy", 2024), ("all", 2025), ("all", 2026)]:
        m, f = market(signals, trades, cohort, year)
        oi = positioning(f)
        valid = oi.oi_flush.notna() & f.r1.notna()
        price = .5 - f.r1.where(valid).groupby(f.day).rank(pct=True)
        scores = {"price_only": price, "oi_only": oi.oi_flush.where(valid),
                  "flush_rebound": oi.flush_rebound.where(valid)}
        if not np.allclose(price + scores["oi_only"], scores["flush_rebound"], equal_nan=True):
            raise ValueError("Unmatched rankings")
        for name, values in scores.items():
            score = spread_frame(m, f, values)
            weights = book_weights(score)
            z = account(m, weights)
            if name == "price_only":
                baseline = z.net
            delta = z.net - baseline
            lo, hi = interval(delta.to_numpy(), 28)
            stats.append(dict(cohort=cohort, year=year, factor=name, net=z.net.sum(),
                              formations=(np.abs(weights[:-7]).sum(axis=1) > 0).sum(),
                              ic=rank_ic(m, score, 7).mean(), paid=z.paid.sum(),
                              joint=z.net.sum() + z.paid.sum() - .001 * z.turnover.sum(),
                              delta=delta.sum(), lo=lo, hi=hi))
            ledger.append(z.assign(factor=name, year=year, cohort=cohort, delta=delta))
    pd.DataFrame(stats).to_csv(RESULTS / "flush_matched.csv", index=False)
    pd.concat(ledger).to_csv(RESULTS / "flush_daily.csv.gz", index_label="day",
                             compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()

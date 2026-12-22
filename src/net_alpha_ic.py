"""Daily rank IC and quintile returns by year. Price labels only, not tradable PnL."""
import numpy as np
import pandas as pd

from net_alpha_audit import portfolio, source
from net_alpha_data import RESULTS
from net_alpha_engine import market
from net_alpha_pairs import interval
from net_alpha_screen import rank_ic


def main():
    output = []
    for early in (True, False):
        signals, trades = source(early)
        for year in ([2021, 2022] if early else [2023, 2024, 2025, 2026]):
            m, f = market(signals, trades, "all", year)
            for factor in ("persistent", "nonlottery", "flow_liquid"):
                scores, _ = portfolio(m, f, factor)
                ic = rank_ic(m, scores, 7).dropna()
                bounds = interval(ic.to_numpy(), 28) / len(ic)
                score = pd.DataFrame(scores[:-7])
                future = pd.DataFrame(m.price[7:] / m.price[:-7] - 1)
                valid = future.where(score.notna())
                q = np.ceil(5 * score.rank(axis=1, pct=True))
                result = dict(factor=factor, year=year, n=len(ic), ic=ic.mean(),
                              lo=bounds[0], hi=bounds[1], positive=(ic > 0).mean(),
                              missing=1 - valid.count().sum() / score.count().sum())
                for i in range(1, 6):
                    daily = valid.where(q.eq(i)).mean(axis=1)
                    result[f"q{i}"] = daily.loc[m.days[:-7].isin(ic.index)].mean()
                output.append(result)
    pd.DataFrame(output).to_csv(RESULTS / "rank_ic.csv", index=False)


if __name__ == "__main__":
    main()

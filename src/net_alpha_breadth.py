"""Check transfer to disjoint universes. Never use realized winners for assignment."""
import hashlib

import pandas as pd

from net_alpha_audit import portfolio, source
from net_alpha_data import RESULTS
from net_alpha_engine import account, market


def bucket(name, seed):
    key = f"Crymon/{seed}/{name}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 5


def main(omit=False):
    signals, trades = source()
    names = signals.symbol.unique()
    records = []
    for seed in range(10):
        groups = {s: bucket(s, seed) for s in names}
        for fold in range(5):
            excluded = [s for s in names if (groups[s] == fold) == omit]
            for year in (2025, 2026):
                m, active = market(signals, trades, "all", year, exclude=excluded)
                for factor in ("persistent", "nonlottery"):
                    w = portfolio(m, active, factor)[1]
                    z = account(m, w)
                    records.append(dict(seed=seed, fold=fold, year=year, factor=factor,
                                        active=(z.gross_exposure > 0).sum(), days=len(z),
                                        net=z.net.sum(), no_funding=z.net.sum() + z.paid.sum(),
                                        joint=z.net.sum() + z.paid.sum() - .001 * z.turnover.sum()))
        print(seed, flush=True)
    pd.DataFrame(records).to_csv(RESULTS / ("omission.csv" if omit else "breadth.csv"), index=False)


if __name__ == "__main__":
    main()
    main(omit=True)

"""Deterministic negative control. Randomize each name's order flow orientation, not returns."""
import json

import numpy as np
import pandas as pd

from net_alpha_audit import source
from net_alpha_data import RESULTS
from net_alpha_engine import account, book_weights, market, spread_frame

COUNT = 1024
BASE = 204803


def main():
    signals, trades = source()
    names = sorted(signals.symbol.unique())
    rng = np.random.default_rng(BASE)
    flips = rng.choice([-1., 1.],size=(COUNT,len(names)))
    signs = pd.DataFrame(flips,columns=names)
    ledger = []
    for year in (2025,2026):
        m,f = market(signals,trades,"all",year)
        raw = spread_frame(m,f,f.persistent)
        orientation = signs[m.symbols].to_numpy()
        for i in range(-1, COUNT):
            score = raw if i == -1 else raw*orientation[i]
            z = account(m,book_weights(score))
            ledger.append(dict(year=year,run=i,net=z.net.sum(),before_cash=z.net.sum()+z.paid.sum(),
                               turnover=z.turnover.sum(),funding=-z.paid.sum(),price=z.gross.sum()))
            if i % 128 == 0:
                print(year,i,flush=True)
                pd.DataFrame(ledger).to_csv(RESULTS/"placebo.csv",index=False)
    df = pd.DataFrame(ledger)
    df.to_csv(RESULTS/"placebo.csv",index=False)
    total = df.groupby("run").sum()
    fields = {}
    for col in ["net","before_cash","turnover","funding","price"]:
        value = total.loc[-1,col]
        null = total.loc[0:,col]
        fields[col] = dict(actual=value,median=null.median(),p95=null.quantile(.95),
                           count_at_least=int((null >= value).sum()))
    (RESULTS/"placebo.json").write_text(json.dumps(dict(seed=BASE,draws=COUNT,stats=fields),indent=2))
    print(fields)


if __name__ == "__main__":
    main()
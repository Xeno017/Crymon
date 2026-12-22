"""Post-hoc isolation test. Never use final day counts as features."""
import json

import numpy as np
import pandas as pd

from recovery_events import OUT, RESULTS, ROOT
from recovery_screen import block_draws, net, read_events


def isolated(x):
    # Count all formed triggers, including rows without a future outcome.
    counts = x.groupby("decision").size().sort_index().rolling("3h", closed="right").sum()
    return x.decision.map(counts).eq(1)


def stats(group):
    z = group.loc[group.status == "complete"]
    if z.empty:
        return dict(n=len(group), valid=0)
    v = z.net30
    boot = block_draws(z.day, np.column_stack([v, np.ones(len(v))]))
    valid = boot[:, 1] > 0
    lo, hi = np.quantile(boot[valid, 0]/boot[valid, 1], [.025, .975])
    byname = z.groupby("symbol").net30.agg(["sum", "count"])
    days = z.groupby("day").net30.sum()
    return dict(n=len(group), valid=len(z), days=len(days), symbols=len(byname),
                net10=z.net10.mean()*1e4, net30=v.mean()*1e4,
                lo=lo*1e4, hi=hi*1e4, median=v.median()*1e4, tail=z["tail"].mean(),
                delay=net(z.ret_delay, 30).mean()*1e4, delayed_n=z.ret_delay.count(),
                capped=v.clip(-.1, .1).mean()*1e4,
                lost_exit=(v.sum()-(len(group)-len(z)))/len(group)*1e4,
                ex_top3=v[~z.day.isin(days.nlargest(3).index)].mean()*1e4,
                worst_loo=((v.sum()-byname["sum"])/(len(v)-byname["count"])).min()*1e4)


def main():
    x = read_events()
    fixed = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    x["isolated"] = isolated(x)
    rows = []
    for name, g in [*x.groupby("edge"), ("fixed_other", x[x.symbol.isin(fixed) & (x.edge == "other_break")])]:
        for period, z in [*g.groupby("year"), ("later", g[g.year >= 2025])]:
            for flag, y in z.groupby("isolated"):
                rows.append(dict(group=name, period=period, isolated=flag, **stats(y)))
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "isolation.csv", index=False)
    x[x.isolated & (x.edge == "other_break")].to_parquet(OUT / "isolated.parquet", index=False)
    print(result.loc[result.isolated].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

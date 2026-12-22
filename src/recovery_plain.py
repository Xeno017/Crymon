"""Does RMS normalization add value over ordinary one-day reversal? Paired clock comparisons."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from recovery_costs import main as price
from recovery_events import OUT, PLAN, RESULTS, inventory, load_bars
from recovery_peers import build_panel, estimate, spread
from recovery_screen import read_events
from recovery_settlements import main as download
from recovery_settlements import orders


def prepare(targets=None, prefix="plain"):
    plan = json.loads(PLAN.read_text())
    x = orders("pre_ret") if targets is None else targets
    base = pd.read_parquet(OUT / "peer_orders.parquet")
    common = ["decision", "start", "symbol", "side", "n", "ret_24"]
    z = x[common].merge(base.drop(columns=["start", "n", "side", "ret_24"]),
                        on=["decision", "symbol"], how="left", validate="1:1", indicator=True)
    extra = z[z._merge == "left_only"]
    history = inventory(plan["source"])
    grid = pd.date_range(plan["start"], plan["end_exclusive"], freq="h", inclusive="left")
    for sym, g in extra.groupby("symbol"):
        source = history[history.symbol == sym]
        needed = set()
        for h in (-24, 0, 24):
            needed.update((g.start+pd.Timedelta(hours=h)).dt.strftime("%Y-%m"))
        bars = load_bars(source[source.month.isin(needed)], grid)
        o = bars.open.to_numpy()
        idx = grid.get_indexer(g.start)
        if any(idx < 0):
            raise ValueError("Unexpected entry outside available hours")
        indices = idx[:, None]+np.arange(25)
        values = np.r_[o, np.nan][indices.clip(max=len(o))]
        z.loc[g.index, [f"h{i}" for i in range(25)]] = values
        prior = bars.quote_volume.rolling(24).mean().shift().reindex(g.start)
        z.loc[g.index, "prior_mean"] = prior.to_numpy()
    y = z[z.ret_24.notna()]
    np.testing.assert_allclose(y.ret_24, y.h24/y.h0-1., atol=1e-12)
    z.drop(columns="_merge").to_parquet(OUT / f"{prefix}_orders.parquet", index=False, compression="zstd")


def compare():
    x = build_panel(read_events())
    z = x[x.decision.dt.year >= 2025]
    table = spread(z, "pre_ret", -1)[["decision", "ic"]]
    table["normalized_ic"] = spread(z, "overhang", -1).ic
    for prefix in ["peer", "plain"]:
        net = pd.read_csv(RESULTS / f"{prefix}_pnl.csv", parse_dates=["decision"])[["decision", "net10"]]
        table = table.merge(net.rename(columns={"net10": prefix}), on="decision", validate="1:1", how="left")
    table["net_diff"] = table.plain-table.peer
    table["ic_diff"] = table.ic-table.normalized_ic
    stats = []
    for year, f in [*table.groupby(table.decision.dt.year), ("later", table)]:
        row = dict(period=year, ic_n=f.ic.count(), net_n=f.net_diff.count())
        for key in ["ic", "ic_diff", "net_diff"]:
            row[key] = f[key].mean()
            row.update(estimate(f, key))
        stats.append(row)
    pd.DataFrame(stats).to_csv(RESULTS / "plain_comparison.csv", index=False)
    table.to_csv(RESULTS / "plain_clocks.csv", index=False)
    print(pd.DataFrame(stats).round(5).to_string(index=False))


if __name__ == "__main__":
    with ThreadPoolExecutor(1) as worker:
        pending = worker.submit(download, "pre_ret")
        prepare()
        pending.result()
    price("plain")
    price("plain_window")
    compare()

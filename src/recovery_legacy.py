"""Rerank a pre-2025 universe without requiring current listing or 2026 survival."""
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from recovery_account import run
from recovery_costs import main as costs
from recovery_events import PLAN, RESULTS, inventory
from recovery_peers import build_panel, estimate, spread
from recovery_plain import prepare
from recovery_screen import read_events
from recovery_settlements import main as download
from recovery_settlements import orders


def main():
    cfg = json.loads(PLAN.with_name("recovery_legacy.json").read_text())
    first = inventory(json.loads(PLAN.read_text())["source"]).groupby("symbol").month.min()
    roster = first[(first < cfg["first_month_before"]) & ~first.index.isin(cfg["exclude"])]
    roster.rename("first_month").to_csv(RESULTS / "legacy_symbols.csv")
    x = read_events()
    selected = x[x.symbol.isin(roster.index) & x.year.ge(2025)]
    universe = build_panel(selected)
    records = []
    for key in ["pre_ret", "overhang"]:
        panel = spread(universe, key, -1)
        for period, group in [*panel.groupby(panel.decision.dt.year), ("later", panel)]:
            records.append(dict(factor=key, period=period, clocks=len(group), n=group.ic.count(),
                                ic=group.ic.mean(), price10=group.net_24.mean(), **estimate(group, "ic")))
    result = pd.DataFrame(records)
    result.to_csv(RESULTS / "legacy.csv", index=False)
    print(len(roster), "eligible names,", universe.symbol.nunique(), "emitting")
    print(result.round(5).to_string(index=False), flush=True)
    basket = orders("pre_ret", selected)
    with ThreadPoolExecutor(1) as worker:
        pending = worker.submit(download, "pre_ret", basket)
        prepare(basket, "legacy")
        pending.result()
    costs("legacy_window")
    features = x[["symbol", "decision", "turnover"]].copy()
    features["start"] = features.decision+pd.Timedelta(hours=1)
    rows, daily = run("legacy", features)
    pd.DataFrame(rows).to_csv(RESULTS / "legacy_account.csv", index=False)
    pd.concat(daily).to_csv(RESULTS / "legacy_daily.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()

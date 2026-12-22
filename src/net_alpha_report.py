"""Reconcile the published minute ledger and build a portable, offline viewer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DOCS = Path(__file__).resolve().parents[1] / "docs"
RESULTS = DOCS / "results/net_alpha"
FIELDS = ["net", "turnover", "paid", "gross", "fee", "slip", "reserve", "drift"]


def reconcile(rows, totals):
    dates = pd.to_datetime(rows.day, utc=True)
    expected = pd.date_range("2025-01-01", "2026-11-30", tz="UTC")
    if not expected.equals(pd.DatetimeIndex(dates)) or not dates.dt.year.eq(rows.year).all():
        raise ValueError("Incomplete or misordered daily series")
    if not np.isfinite(rows[FIELDS]).all().all():
        raise ValueError("Nonfinite cash flow")
    net = rows.gross - rows.paid - rows.fee - rows.slip - rows.reserve - rows.drift
    np.testing.assert_allclose(rows.net, net, atol=1e-12)
    np.testing.assert_allclose(rows.fee, rows.turnover * .0005, atol=1e-12)
    for period in ("2025", "2026", "pooled"):
        sample = rows if period == "pooled" else rows[rows.year == int(period)]
        target = totals.loc[period]
        np.testing.assert_allclose(sample[FIELDS].sum(), target[FIELDS].astype(float), atol=1e-10)
        np.testing.assert_allclose(sample.net.sum() - .001 * sample.turnover.sum(), target.stress)


def main():
    daily = pd.read_csv(RESULTS / "unified_daily.csv.gz").query("scenario == 'minute'")
    totals = pd.read_csv(RESULTS / "unified.csv").query("scenario == 'minute'")
    data = {}
    for name, rows in daily.groupby("factor"):
        reconcile(rows, totals[totals.factor == name].set_index("year"))
        data[name] = rows[FIELDS].round(12).values.tolist()
    if set(data) != {"persistent", "equal_mix", "flow_liquid", "nonlottery"}:
        raise ValueError("Unexpected factor set")
    folder = RESULTS / "diversify/transfer"
    minute = pd.read_csv(folder / "daily.csv.gz")
    assets = pd.read_csv(folder / "assets.csv.gz")
    contributions = {}
    for name in ["persistent", "trend28", "spread", "mix75"]:
        g = minute[minute.name == name]
        cash = g.groupby("year")[FIELDS].sum()
        cash.index = cash.index.astype(str)
        cash.loc["pooled"] = cash.sum()
        cash["stress"] = cash.net - .001 * cash.turnover
        reconcile(g, cash)
        if name in data:
            np.testing.assert_allclose(data[name], g[FIELDS], atol=1e-10)
        data[name] = g[FIELDS].round(12).values.tolist()
        names = assets[(assets.name == name) & (assets.turnover > 0)]
        np.testing.assert_allclose(names.groupby("year")[FIELDS[:3]].sum(),
                                   g.groupby("year")[FIELDS[:3]].sum(), atol=1e-10)
        contributions[name] = names[["year", "symbol", *FIELDS[:3]]].values.tolist()
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    html = html.replace("__ASSETS__", json.dumps(contributions, allow_nan=False).replace("<", r"\u003c"))
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (DOCS / "NET_ALPHA_LAB.html").write_text(html.replace("__LEDGER__", payload), encoding="utf-8")
    print("Reconciled", sum(map(len, data.values())), "daily records")


if __name__ == "__main__":
    main()

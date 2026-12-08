"""Decompose the frozen carry rule without fitting another factor."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research_derivatives import ROOT


def summarize(curve: pd.DataFrame, sample: str) -> tuple[dict, list[dict]]:
    required = {"timestamp", "price", "funding", "cost", "net"}
    if not required <= set(curve):
        raise ValueError(f"Missing columns: {required - set(curve)}")
    curve = curve.copy()
    curve["timestamp"] = pd.to_datetime(curve.timestamp, utc=True)
    curve = curve.sort_values("timestamp")
    if curve.timestamp.duplicated().any():
        raise ValueError("Duplicate holding periods")
    if not np.allclose(curve.price + curve.funding - curve.cost, curve.net,
                       rtol=0, atol=1e-10):
        raise ValueError("Component reconciliation failed")
    curve["funding_less_cost"] = curve.funding - curve.cost
    curve["month"] = curve.timestamp.dt.strftime("%Y-%m")
    monthly = curve.groupby("month")[["price", "funding", "cost", "net",
                                       "funding_less_cost"]].sum()
    row = {"sample": sample, "days": len(curve),
           "compounded_net": float(np.prod(1 + curve.net) - 1),
           "arithmetic_price": float(curve.price.sum()),
           "arithmetic_funding": float(curve.funding.sum()),
           "arithmetic_cost": float(curve.cost.sum()),
           "arithmetic_funding_less_cost": float(curve.funding_less_cost.sum()),
           "months": len(monthly),
           "months_net_negative": int((monthly.net < 0).sum()),
           "months_funding_less_cost_negative": int((monthly.funding_less_cost < 0).sum()),
           "largest_price_month": monthly.price.idxmax(),
           "largest_price_month_sum": float(monthly.price.max())}
    month_rows = monthly.reset_index().assign(sample=sample).to_dict(orient="records")
    return row, month_rows


def main() -> None:
    out = ROOT / "outputs"
    original = pd.read_csv(out / "derivatives_curves.csv.gz")
    original = original.loc[original.factor.eq("carry_7d")]
    rows, months = [], []
    for split in ("development", "validation"):
        row, month_rows = summarize(original.loc[original.split.eq(split)], split)
        rows.append(row)
        months.extend(month_rows)
    # The frozen 2026 record has unresolved funding gaps; label it provisional
    # and keep it separate from the verified historical source period.
    provisional = pd.read_csv(out / "funding_holdout2026_provisional_curves.csv.gz")
    provisional = provisional.loc[provisional.cost_bps.eq(10)]
    row, month_rows = summarize(provisional, "2026_provisional_unverified_funding_gaps")
    rows.append(row)
    months.extend(month_rows)
    pd.DataFrame(rows).to_csv(out / "carry_mechanism.csv", index=False)
    pd.DataFrame(months).to_csv(out / "carry_mechanism_months.csv", index=False)
    (out / "carry_mechanism_protocol.json").write_text(json.dumps({
        "status": "completed", "type": "post-result attribution; no new candidate or selection",
        "source": "carry_7d 10bps historical curves and separately labeled 2026 provisional curves",
        "arithmetic": "component sums are daily return contributions; not compounded counterfactuals",
        "2026_warning": "five 2026-06-24 funding gaps unresolved; provisional only",
        "reconciliation": "price+funding-cost=net for each period, tolerance 1e-10",
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

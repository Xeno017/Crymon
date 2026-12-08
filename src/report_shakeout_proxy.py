"""Fixed descriptive robustness summaries for the historical shakeout proxy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research_derivatives import ROOT


def main() -> None:
    data = pd.read_csv(ROOT / "outputs/shakeout_proxy_events.csv.gz", parse_dates=["event_time"])
    data["year"] = data.event_time.dt.year
    rows = []
    for (direction, horizon, year), sub in data.groupby(["direction", "horizon_hours", "year"]):
        month = sub.groupby("month").excess_vs_control.mean().dropna()
        rng = np.random.default_rng(41)
        draws = rng.choice(month.to_numpy(), size=(2000, len(month)), replace=True).mean(axis=1)
        by_coin = sub.groupby("symbol").excess_vs_control.sum().sort_values(ascending=False)
        top3 = list(by_coin.head(3).index)
        rows.append({"direction": direction, "horizon_hours": horizon, "year": year,
                     "events": len(sub), "months": len(month),
                     "mean_forward": sub.directional_forward_return.mean(),
                     "mean_delayed": sub.directional_delayed_return.mean(),
                     "mean_excess_vs_control": sub.excess_vs_control.mean(),
                     "month_balanced_excess_mean": month.mean(),
                     "month_bootstrap_low": np.quantile(draws, .025),
                     "month_bootstrap_high": np.quantile(draws, .975),
                     "top3_excess_symbols_posthoc": ",".join(top3),
                     "excess_without_top3_posthoc": sub.loc[~sub.symbol.isin(top3), "excess_vs_control"].mean()})
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "outputs/shakeout_proxy_robustness.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

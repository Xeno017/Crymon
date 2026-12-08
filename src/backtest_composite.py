from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from crypto_alpha.portfolio import build_composite_weights, performance_metrics, run_backtest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data_path = ROOT / "data" / "research_panel.csv.gz"
    output_dir = ROOT / "outputs"
    config = json.loads((ROOT / "config" / "research.json").read_text(encoding="utf-8"))
    panel = pd.read_csv(data_path, compression="gzip", parse_dates=["timestamp"], index_col="timestamp")
    boundaries = {
        "development": (None, pd.Timestamp(config["development_end"])),
        "validation": (pd.Timestamp(config["development_end"]), pd.Timestamp(config["validation_end"])),
        "test": (pd.Timestamp(config["validation_end"]), pd.Timestamp(config["test_end"])),
    }
    rows = []
    all_results = []
    all_positions = []
    for rebalance_hours in (4, 24):
        weights = build_composite_weights(panel, rebalance_hours=rebalance_hours)
        results, positions = run_backtest(
            panel, weights, holding_hours=rebalance_hours, one_way_cost_bps=10.0
        )
        results.insert(0, "strategy", f"composite_{rebalance_hours}h")
        positions.insert(0, "strategy", f"composite_{rebalance_hours}h")
        all_results.append(results.reset_index())
        all_positions.append(positions.reset_index())
        for split, (start, end) in boundaries.items():
            mask = results.index <= end
            if start is not None:
                mask &= results.index > start
            split_results = results.loc[mask]
            for return_type in ("gross_return", "net_return"):
                metrics = performance_metrics(
                    split_results[return_type], periods_per_year=(24 // rebalance_hours) * 365
                )
                rows.append({
                    "strategy": f"composite_{rebalance_hours}h",
                    "split": split,
                    "return_type": return_type.replace("_return", ""),
                    "mean_turnover": float(split_results["turnover"].mean()),
                    "one_way_cost_bps": 10.0,
                    **metrics,
                })
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "composite_backtest_summary.csv", index=False)
    pd.concat(all_results, ignore_index=True).to_csv(
        output_dir / "composite_backtest_timeseries.csv", index=False
    )
    pd.concat(all_positions, ignore_index=True).to_csv(
        output_dir / "composite_positions.csv.gz", index=False, compression="gzip"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

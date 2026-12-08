"""Post-screen, fixed-horizon rank-IC diagnostic on reused historical data."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from replay_open_interest import prepare_inputs
from research_derivatives import ROOT, load_kind
from search_orderflow import bootstrap_mean_interval


def daily_rank_ic(signal: pd.DataFrame, target: pd.DataFrame,
                  eligible: pd.DataFrame) -> pd.Series:
    """Cross-sectional Spearman correlation, requiring ten observed assets."""
    valid = eligible & signal.replace([np.inf, -np.inf], np.nan).notna() & target.notna()
    x = signal.where(valid).rank(axis=1)
    y = target.where(valid).rank(axis=1)
    ic = x.corrwith(y, axis=1)
    return ic.where(valid.sum(axis=1) >= 10)


def main() -> None:
    out = ROOT / "outputs"
    protocol = {
        "status": "running",
        "type": "post-screen descriptive; reused 2023-2024 splits only",
        "signals": ["carry_control", "accounts_crowding_contra", "oi_flow_1d", "oi_flow_7d"],
        "horizons_hours": [4, 24],
        "target": "futures open-to-open price return from UTC01 to UTC05/next-day01; excludes funding and costs",
        "timing": "score after UTC00 completed bar; OI source assumed available after 60min",
        "decision": "positive rank IC in both splits is descriptive only; no new holdout or investable claim",
        "uncertainty": "14-day circular bootstrap 2000 draws seed41; no selection correction",
    }
    path = out / "horizon_ic_protocol.json"
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    inputs, candidates, eligible, original, fingerprint = prepare_inputs()
    op, _, _, quote, _, carry, _ = inputs
    raw = load_kind("klines")
    buy = raw.pivot(columns="symbol", values="taker_buy_quote_volume").reindex(
        index=quote.index, columns=quote.columns)
    pressure = 2 * buy / quote.where(quote > 0) - 1
    oi = pd.read_csv(ROOT / "data/derivatives/metrics_full_60m_sum_open_interest.csv.gz",
                     index_col=0, parse_dates=True).reindex(index=quote.index, columns=quote.columns)
    scores = {
        "carry_control": candidates["carry_control"],
        "accounts_crowding_contra": candidates["accounts_crowding_contra"],
        "oi_flow_1d": -np.log(oi / oi.shift(24)).clip(lower=0) * pressure.rolling(24, min_periods=24).mean(),
        "oi_flow_7d": -np.log(oi / oi.shift(168)).clip(lower=0) * pressure.rolling(168, min_periods=168).mean(),
    }
    times = carry.index
    common = eligible.copy()
    for score in scores.values():
        common &= score.reindex(times).replace([np.inf, -np.inf], np.nan).notna()
    rows = []
    for horizon in protocol["horizons_hours"]:
        forward = (op.shift(-(horizon + 1)) / op.shift(-1) - 1).reindex(times)
        target_mask = common & forward.notna()
        for split, first, last in [("development", "2023-02-01", "2024-06-29"),
                                   ("validation", "2024-07-01", "2024-12-29")]:
            period = (times >= first) & (times <= last)
            mask = target_mask.loc[period]
            control = daily_rank_ic(scores["carry_control"].reindex(times).loc[period],
                                    forward.loc[period], mask)
            for name, score in scores.items():
                ic = daily_rank_ic(score.reindex(times).loc[period], forward.loc[period], mask)
                paired = pd.concat([ic, control], axis=1).dropna()
                if len(paired) < 30:
                    raise ValueError(f"Insufficient matched dates: {name} {split} {horizon}")
                ci = bootstrap_mean_interval(paired.iloc[:, 0])
                diff_ci = bootstrap_mean_interval(paired.iloc[:, 0] - paired.iloc[:, 1])
                rows.append({"factor": name, "split": split, "horizon_hours": horizon,
                             "days": len(paired), "median_assets": mask.sum(axis=1).median(),
                             "mean_rank_ic": paired.iloc[:, 0].mean(),
                             "ic_ci_low": ci[0], "ic_ci_high": ci[1],
                             "mean_ic_vs_carry": (paired.iloc[:, 0] - paired.iloc[:, 1]).mean(),
                             "delta_ci_low": diff_ci[0], "delta_ci_high": diff_ci[1]})
                print(name, split, horizon, f"IC={rows[-1]['mean_rank_ic']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "horizon_ic.csv", index=False)
    protocol.update({"status": "completed", "source_fingerprint": fingerprint,
                     "original_study_plan_sha256": original["plan_sha256"]})
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

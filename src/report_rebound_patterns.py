"""Finite post-screen pattern diagnostics on the fixed shakeout event set."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research_derivatives import ROOT
from research_shakeout_matched import block_interval


def main():
    data = pd.read_csv(ROOT / "outputs/rebound_expansion_events.csv.gz",
                       parse_dates=["event_time"])
    data = data.loc[(data.direction == "uptrend_dip") & data.excess.notna()].copy()
    patterns = {
        "sweep_reclaim_prior24h_low": data.sweep_reclaim.astype(bool),
        "close_in_upper_half_of_shock_hour": data.close_location.ge(0.5),
        "prior30d_runup_at_least_2x": data.prior_30d_runup.ge(1.0),
        "outperformed_btc_prior24h": data.relative_strength_24h.gt(0),
        "btc_prior24h_positive": data.btc_prior_24h.gt(0),
    }
    rows = []
    for pattern, indicator in patterns.items():
        data["condition"] = indicator
        for (cohort, year, condition), group in data.groupby(["cohort", "year", "condition"]):
            if len(group) >= 20:
                low, high = block_interval(group.event_time, group.excess, year)
                idio_low, idio_high = block_interval(group.event_time,
                                                      group.btc_adjusted_excess, year)
            else:
                low = high = idio_low = idio_high = np.nan
            rows.append({"pattern": pattern, "cohort": cohort, "year": year,
                "condition": bool(condition), "events": len(group), "symbols": group.symbol.nunique(),
                "mean_forward": group.forward.mean(), "mean_excess": group.excess.mean(),
                "block14_low": low, "block14_high": high,
                "btc_adjusted_excess": group.btc_adjusted_excess.mean(),
                "btc_adjusted_block14_low": idio_low,
                "btc_adjusted_block14_high": idio_high})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "docs/results/rebound_pattern_diagnostics.csv", index=False)
    protocol = {"status": "completed", "type": "exploratory post-screen diagnostics on retrospectively selected 2024-2026 events",
        "patterns": ["sweep below prior24h low and close back above it",
                     "shock-hour close in upper half of its high-low range",
                     "prior30d close at least 2x its trailing30d low",
                     "coin prior24h return exceeds BTC prior24h return",
                     "BTC prior24h return is positive"],
        "outcome": "unchanged next-open-to-24h-later-open event return and matched-control excess",
        "inference": "14-day calendar-block bootstrap by year/cohort/pattern; condition groups can be small",
        "minimum_events_for_interval": 20,
        "warning": "Thresholds are exploratory diagnostics on already-inspected history; no multiple-test correction, funding, fees, liquidation labels or prospective validation. Do not promote a positive cell into a proven factor."}
    (ROOT / "docs/results/rebound_pattern_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Auditable single-coin replay response and cost ledger; never places orders."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from crypto_alpha.single_coin_shock import MINUTE, _prepare, _replay_prepared

HORIZONS = (5, 30, 60)
ONE_WAY_BPS = (10, 30)
LEDGER_ID = "spot_price_proxy_v1"


def outcome_ledger(minutes: pd.DataFrame, as_of: str | pd.Timestamp) -> dict:
    """Attach only matured price proxies, without changing the underlying signal ledger."""
    prepared = _prepare(minutes, as_of)
    report = _replay_prepared(prepared)
    rows = []
    for event in report["events"]:
        start = pd.Timestamp(event["shock_started_at"])
        entry = start + 6 * MINUTE
        first = entry - MINUTE
        last_exit = entry + HORIZONS[-1] * MINUTE
        maturity = last_exit + MINUTE
        row = {
            **event, "scheduled_entry_at": entry.isoformat(),
            "clock_matures_at": maturity.isoformat(),
            "interpretation": ("spot_long_price_proxy" if event["direction"] == "down"
                               else "short_direction_price_only"),
            "outcome_status": "waiting_for_clock",
            "outcome_known_at": None,
            "unavailable_minutes_as_of": None,
            "entry_open_proxy": None, "recross_30m": None, "end_inside_30m": None,
            "horizons": [],
        }
        rows.append(row)
        if prepared.as_of < maturity:
            continue
        expected = pd.date_range(first, last_exit, freq="min")
        window = prepared.candle.reindex(expected)
        missing = int(window.open.isna().sum())
        row["unavailable_minutes_as_of"] = missing
        if missing:
            # An archive hole, disputed bar, or delayed receipt can cause this.
            # It is not an observed zero return or a valid price observation.
            row["outcome_status"] = "incomplete_or_unreceived"
            continue
        decision = pd.Timestamp(event["detected_at"])
        if decision >= entry:
            raise RuntimeError("Signal unknowable before its scheduled entry")
        received = pd.to_datetime(int(window.receipt_ms.max()), unit="ms", utc=True)
        row["outcome_status"] = "observed_price_proxy"
        row["outcome_known_at"] = received.isoformat()
        px0 = float(window.open.at[entry])
        row["entry_open_proxy"] = px0
        side = 1 if event["direction"] == "down" else -1
        for h in HORIZONS:
            exit_time = entry + h * MINUTE
            px1 = float(window.open.at[exit_time])
            ratio = px1 / px0
            signed = side * (ratio - 1) * 10_000
            row["horizons"].append({
                "hold_minutes": h, "exit_at": exit_time.isoformat(), "exit_open_proxy": px1,
                "signed_price_bps": signed,
                "net_proxy_by_one_way_bps": {str(fee): signed - fee * (1 + ratio)
                                             for fee in ONE_WAY_BPS},
            })
        boundary = event["range_low"] if side > 0 else event["range_high"]
        closes = window.close.loc[entry:entry + 29 * MINUTE]
        row["recross_30m"] = bool((side * (closes - boundary) >= 0).any())
        final = window.open.at[entry + 30 * MINUTE]
        row["end_inside_30m"] = bool(event["range_low"] <= final <= event["range_high"])

    counts = Counter((x["direction"], x["arm"], x["outcome_status"]) for x in rows)
    report["events"] = rows
    report["outcome_ledger"] = {
        "id": LEDGER_ID, "primary_hold_minutes": 30, "hold_minutes": list(HORIZONS),
        "one_way_cost_assumptions_bps": list(ONE_WAY_BPS),
        "returns_are_execution_claims": False,
        "counts": [{"direction": d, "arm": a, "status": s, "events": n}
                   for (d, a, s), n in sorted(counts.items())],
    }
    return report

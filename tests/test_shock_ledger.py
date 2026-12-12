from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pandas as pd
import pytest
from test_single_coin_shock import CLI, minutes

from crypto_alpha.shock_ledger import outcome_ledger
from crypto_alpha.single_coin_shock import MINUTE, replay


def test_waiting_and_late_receipt_are_distinct_never_returns():
    a = minutes()
    a.loc[180, "available_at"] = a.available_at.iloc[189]
    before, = outcome_ledger(a, a.available_at.iloc[185])["events"]
    assert before["outcome_status"] == "waiting_for_clock"
    missing, = outcome_ledger(a, a.available_at.iloc[186])["events"]
    assert missing["outcome_status"] == "incomplete_or_unreceived"
    assert missing["unavailable_minutes_as_of"] == 1
    assert before["horizons"] == missing["horizons"] == []
    assert before["entry_open_proxy"] is None and missing["outcome_known_at"] is None
    mature, = outcome_ledger(a, a.available_at.iloc[189])["events"]
    assert mature["outcome_status"] == "observed_price_proxy"
    assert mature["outcome_known_at"] == a.available_at.iloc[189].isoformat()


@pytest.mark.parametrize("minute", [125, 126, 136, 156, 186])
def test_unusable_minute_in_any_part_of_required_window(minute):
    a = minutes()
    a.loc[minute, "usable"] = False
    result = outcome_ledger(a, a.available_at.iloc[-1])
    event, = result["events"]
    assert event["outcome_status"] == "incomplete_or_unreceived"
    assert event["unavailable_minutes_as_of"] == 1 and not event["horizons"]
    assert event["event_id"] == replay(a, a.available_at.iloc[-1])["events"][0]["event_id"]


def test_calculate_proxy_from_scheduled_open_and_exit_not_confirmation_close():
    a = minutes()
    a.loc[126, ["open", "high", "low", "close"]] = 98.0
    a.loc[140, ["open", "high", "low", "close"]] = 100.0
    a.loc[156, ["open", "high", "low", "close"]] = 100.0
    evt, = outcome_ledger(a, a.available_at.iloc[-1])["events"]
    assert evt["scheduled_entry_at"] == a.timestamp.iloc[126].isoformat()
    assert evt["clock_matures_at"] == (a.timestamp.iloc[186] + MINUTE).isoformat()
    assert evt["entry_open_proxy"] == 98.
    assert evt["recross_30m"] and evt["end_inside_30m"]
    r = evt["horizons"][1]
    ratio = 100 / 98
    assert r["hold_minutes"] == 30 and r["exit_open_proxy"] == 100
    assert r["signed_price_bps"] == pytest.approx(1e4 * (ratio - 1))
    assert r["net_proxy_by_one_way_bps"]["10"] == pytest.approx(
        r["signed_price_bps"] - 10 * (1 + ratio)
    )


def test_up_break_is_price_only_and_cost_is_charged_on_both_notionals():
    a = minutes(1)
    a.loc[156, ["open", "high", "low", "close"]] = 100.0
    report = outcome_ledger(a, a.available_at.iloc[-1])
    evt, = report["events"]
    assert evt["interpretation"] == "short_direction_price_only"
    r = evt["horizons"][1]
    ratio = 100 / 101
    assert r["signed_price_bps"] == pytest.approx(1e4 * (1 - ratio))
    assert r["net_proxy_by_one_way_bps"]["30"] == pytest.approx(
        r["signed_price_bps"] - 30 * (1 + ratio)
    )
    assert not report["outcome_ledger"]["returns_are_execution_claims"]


def test_no_new_conflict_from_appending_data_after_as_of():
    a = minutes()
    stamp = a.available_at.iloc[186]
    assert outcome_ledger(a, stamp) == outcome_ledger(a.iloc[:187], stamp)
    a.loc[187:, "close"] = pd.NA
    assert outcome_ledger(a, stamp) == outcome_ledger(a.iloc[:187], stamp)


def test_shock_outcomes_cli_honors_input_hash(tmp_path):
    a = minutes()
    p = tmp_path / "audited.parquet"
    a.to_parquet(p)
    r = subprocess.run(
        [sys.executable, str(CLI), "shock-outcomes", "--minutes", str(p),
         "--as-of", a.available_at.iloc[-1].isoformat()],
        check=True, capture_output=True, text=True,
    )
    response = json.loads(r.stdout)
    assert response["input_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert response["outcome_ledger"]["primary_hold_minutes"] == 30
    assert len(response["events"][0]["horizons"]) == 3

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from crypto_alpha.single_coin_shock import MINUTE, replay

CLI = Path(__file__).resolve().parents[1] / "src" / "factor_lab.py"


def minutes(direction: int = -1) -> pd.DataFrame:
    t = pd.date_range("2025-08-01T00:00:00Z", periods=190, freq="min")
    a = pd.DataFrame({
        "symbol": "BTCUSDT", "timestamp": t, "available_at": t + MINUTE, "usable": True,
        "open": 100., "high": 100.1, "low": 99.9, "close": 100.,
        "volume": 1., "quote_volume": 100., "trade_count": 1,
    })
    a.loc[124, ["high" if direction > 0 else "low", "close"]] = 100. + direction
    a.loc[125:, ["open", "high", "low", "close"]] = 100. + direction
    return a


@pytest.mark.parametrize(("direction", "label"), [(1, "up"), (-1, "down")])
def test_detects_a_complete_break_in_each_direction(direction, label):
    a = minutes(direction)
    cutoff = a.available_at.iloc[124]
    before = replay(a, cutoff - pd.Timedelta(milliseconds=1))
    assert before["events"] == []
    after = replay(a, cutoff)
    event, = after["events"]
    assert event["direction"] == label and event["arm"] == "calm"
    assert event["detected_at"] == cutoff.isoformat()
    assert event["range_high"] == 100.1 and event["range_low"] == 99.9
    assert after == replay(a.iloc[:125], cutoff)
    assert replay(a.sample(frac=1, random_state=5), cutoff) == after


def test_same_shock_nonflat_is_only_a_control():
    a = minutes()
    a.loc[25, "high"] = 102.0
    event, = replay(a, a.available_at.iloc[-1])["events"]
    assert event["arm"] == "non_calm_control"


def test_missing_zero_or_source_conflict_does_not_look_calm():
    a = minutes()
    as_of = a.available_at.iloc[124]
    assert replay(a.drop(25), as_of)["events"] == []
    a.loc[25, "usable"] = False
    assert replay(a, as_of)["events"] == []
    a.loc[25, "usable"] = True
    a.loc[25, "trade_count"] = 0
    assert replay(a, as_of)["events"] == []


def test_wick_only_or_already_outside_open_is_not_a_break():
    a = minutes()
    cutoff = a.available_at.iloc[124]
    a.loc[124, "close"] = 100.
    assert replay(a, cutoff)["events"] == []
    a.loc[124, "close"] = 99.
    a.loc[120, ["open", "low"]] = 99.8
    assert replay(a, cutoff)["events"] == []


def test_late_receipt_preserves_known_time_or_misses_entry_boundary():
    a = minutes()
    cutoff = a.available_at.iloc[124]
    a.loc[124, "available_at"] = cutoff + pd.Timedelta(seconds=1)
    assert replay(a, cutoff)["events"] == []
    event, = replay(a, cutoff + pd.Timedelta(seconds=1))["events"]
    assert event["detected_at"] == a.available_at.iloc[124].isoformat()
    a.loc[124, "available_at"] = cutoff + MINUTE
    result = replay(a, cutoff + MINUTE)
    assert result["late_windows"] == 1 and result["events"] == []


@pytest.mark.parametrize("fault", ["mixed", "duplicate", "naive", "premature", "missing_usable"])
def test_rejects_structural_errors(fault):
    a = minutes()
    cutoff = a.available_at.iloc[-1]
    if fault == "mixed":
        a.loc[1, "symbol"] = "ETHUSDT"
    elif fault == "duplicate":
        a.loc[1, "timestamp"] = a.timestamp.iloc[0]
    elif fault == "naive":
        a["available_at"] = a.available_at.dt.tz_localize(None)
    elif fault == "premature":
        a.loc[1, "available_at"] = a.timestamp.iloc[1]
    else:
        a = a.drop(columns="usable")
    with pytest.raises(ValueError):
        replay(a, cutoff)


def test_primary_cli_replays_and_hashes_input(tmp_path):
    a = minutes()
    f = tmp_path / "audited_input.csv"
    a.to_csv(f, index=False)
    result = subprocess.run(
        [sys.executable, str(CLI), "shock-replay", "--minutes", str(f),
         "--as-of", a.available_at.iloc[124].isoformat()],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    assert report["input_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert report["scope"] == "single_coin" and report["research_only"]
    assert len(report["events"]) == 1


def test_audit_distinguishes_missing_late_and_ready_without_declaring_a_signal():
    a = minutes().iloc[:131].copy()
    a.loc[124, "available_at"] += MINUTE
    a.loc[124, "close"] = 100.
    cutoff = a.available_at.iloc[-1]
    both = replay(a, cutoff)
    assert both["events"] == []
    assert both["window_coverage"] == {
        "expected": 2, "incomplete": 0, "complete_but_late": 1, "ready": 1,
    }
    a.loc[127, "available_at"] = cutoff + MINUTE
    missing = replay(a, cutoff)
    assert missing == replay(a.drop(127), cutoff)
    assert missing["window_coverage"] == {
        "expected": 2, "incomplete": 1, "complete_but_late": 1, "ready": 0,
    }
    assert replay(a.iloc[1:125], cutoff)["window_coverage"]["expected"] == 0


def test_decision_funnel_partitions_ready_windows_before_long_only_filter():
    a = minutes()
    cutoff = a.available_at.iloc[124]
    first = replay(a, cutoff)
    assert first["decision_funnel"] == dict(no_range_break=0, unclassified_range=0,
                                            cooldown=0, formed_down=1, formed_up=0)
    a.loc[25, "high"] = 101.
    in_between = replay(a, cutoff)
    assert in_between["decision_funnel"]["unclassified_range"] == 1
    assert not in_between["events"]
    up = minutes(1)
    assert replay(up, cutoff)["decision_funnel"]["formed_up"] == 1
    for result in (first, in_between, replay(up, cutoff), replay(a, a.available_at.iloc[-1])):
        assert sum(result["decision_funnel"].values()) == result["window_coverage"]["ready"]


def test_same_direction_cooldown_is_counted_but_not_logged_as_a_decision():
    a = minutes()
    a.loc[124, ["low", "close"]] = 98.
    a.loc[125:154, ["open", "high", "low", "close"]] = [100., 100.1, 99.9, 100.]
    a.loc[154, ["low", "close"]] = 97.
    report = replay(a, a.available_at.iloc[154])
    assert report["decision_funnel"]["cooldown"] == 1
    assert report["decision_funnel"]["formed_down"] == len(report["events"]) == 1
    assert sum(report["decision_funnel"].values()) == report["window_coverage"]["ready"]

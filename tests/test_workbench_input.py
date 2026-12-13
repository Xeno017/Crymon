from __future__ import annotations

import json

import pytest
from test_shock_inputs import archive, candle, manifest

from crypto_alpha.shock_inputs import write_inputs
from crypto_alpha.workbench_input import coverage_counts, run_workbench


@pytest.fixture
def bundle(tmp_path):
    t0, t1 = "2025-07-01T00:00:00", "2025-07-01T00:01:00"
    day = archive(tmp_path, "2025-07-01", [candle(t0), candle(t1)])
    month = archive(tmp_path, "2025-07", [candle(t0), candle(t1, px="101.0")])
    output = tmp_path / "btc"
    write_inputs(manifest(tmp_path, [day, month]), output)
    return (output / "minutes.parquet").read_bytes(), (output / "audit.json").read_bytes()


def test_audit_cutoff_applies_to_workbench_upload(bundle):
    data, audit = bundle
    ledger, r = run_workbench(data, audit, "2025-07-01T00:01:00Z")
    assert ledger["minute_rows_as_of"] == 1 and r["source"]["minute_rows_as_of"] == 1
    assert r["source"]["archive_bundle_consistent"] is True
    assert r["source"]["receipt_provenance_verified"] is False
    assert r["source"]["receipt_basis"] == "modeled"
    assert r["source"]["audit"]["quality_counts"] == {"verified_agreement": 1}
    _, r = run_workbench(data, audit, "2025-07-01T00:02:00Z")
    assert r["source"]["audit"]["quality_counts"] == {"cross_source_conflict": 1, "verified_agreement": 1}


def test_audit_upload_mismatch_stops_before_training(bundle, monkeypatch):
    data, audit = bundle
    wrong = json.loads(audit)
    wrong["minutes_parquet_sha256"] = "0" * 64
    monkeypatch.setattr("crypto_alpha.workbench_input.evaluate",
                        lambda *_: pytest.fail("Unexpected model training"))
    with pytest.raises(ValueError, match="does not match"):
        run_workbench(data, json.dumps(wrong).encode(), "2025-07-01T00:01:00Z")


def test_unaccompanied_upload_does_not_gain_provenance_claim(bundle):
    data, _ = bundle
    _, r = run_workbench(data, None, "2025-07-01T00:01:00Z")
    assert r["source"]["audit"] is None and r["source"]["archive_bundle_consistent"] is False
    assert r["source"]["receipt_basis"] == "unknown"


def test_coverage_partitions_each_formed_decision_once():
    p = {"historical_base_rate": 0.4, "logistic": 0.4, "xgboost": 0.4}
    rows = [
        {"label": 0, "p": p, "status": "observed_price_proxy"},
        {"label": None, "p": p, "status": "awaiting_exit_clock"},
        {"label": 1, "p": {}, "status": "observed_price_proxy"},
        {"label": None, "p": {}, "status": "exit_proxy_unavailable"},
    ]
    result = coverage_counts(rows)
    assert result.pop("by_event_status") == {"awaiting_exit_clock": 1, "exit_proxy_unavailable": 1,
                                             "observed_price_proxy": 2}
    assert sum(result.values()) == 4 and set(result.values()) == {1}


def test_prepare_returns_auditable_replay_without_fitting(bundle, monkeypatch):
    from crypto_alpha.workbench_input import prepare_workbench

    monkeypatch.setattr("crypto_alpha.workbench_input.evaluate",
                        lambda *_: pytest.fail("Price-only replay must not fit models"))
    payload, audit = bundle
    replay = prepare_workbench(payload, audit, "2025-07-01T00:02:00Z")
    assert replay.source["archive_bundle_consistent"] is True
    assert replay.source["minute_rows_as_of"] == 2
    assert replay.prepared.candle.shape[0] == 2
    assert replay.ledger["unusable_minute_rows"] == 1


def test_split_api_trains_on_same_validated_ledger_without_loading_again(monkeypatch):
    from crypto_alpha.workbench_input import prepare_workbench, train_workbench

    replay = prepare_workbench(None, None, "")
    monkeypatch.setattr("crypto_alpha.workbench_input._load",
                        lambda *_args, **_kwargs: pytest.fail("Training must reuse validated input"))
    seen = []

    def check(ledger):
        seen.append(ledger)
        return {"predictions": []}

    monkeypatch.setattr("crypto_alpha.workbench_input.evaluate", check)
    trained = train_workbench(replay)
    assert len(seen) == 1 and seen[0] is replay.ledger
    assert trained["source"]["kind"] == "synthetic"

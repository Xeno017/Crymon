import json

import pytest

from crypto_alpha.shape_review import export_ratings, import_ratings

FIXTURE = {"sha256": None, "audit": None, "fixture_id": "crymon_synthetic_minutes_v1"}
REAL = {"sha256": "a"*64, "audit": {"audit_sha256": "b"*64}}
CASES = {"0"*64, "1"*64}


def test_review_round_trip_and_idempotent_merge():
    codes = sorted(CASES)
    now = {codes[0]: "fits"}
    raw = export_ratings(FIXTURE, {codes[0]: "fits", codes[1]: "uncertain"}).encode()
    result, added = import_ratings(raw, FIXTURE, CASES, now)
    assert result == {codes[0]: "fits", codes[1]: "uncertain"} and added == 1
    assert len(now) == 1 and import_ratings(raw, FIXTURE, CASES, result)[1] == 0


@pytest.mark.parametrize("bad", ["unseen", "source", "sidecar", "conflict", "duplicate", "value"])
def test_bad_imports_are_atomic(bad):
    a, b = sorted(CASES)
    raw = json.loads(export_ratings(REAL, {b: "fits"}))
    case_set, saved = CASES.copy(), {a: "fits"}
    if bad == "unseen":
        case_set.remove(b)
    if bad == "source":
        raw["input_sha256"] = "z" * 64
    if bad == "sidecar":
        raw["audit_sha256"] = None
    if bad == "conflict":
        raw["ratings"].append({"case": a, "rating": "does_not_fit"})
    if bad == "duplicate":
        raw["ratings"].append(raw["ratings"][0])
    if bad == "value":
        raw["ratings"][0]["rating"] = {"x": 1}
    with pytest.raises(ValueError):
        import_ratings(json.dumps(raw).encode(), REAL, case_set, saved)
    assert saved == {a: "fits"}


def test_duplicate_json_keys_refused():
    with pytest.raises(ValueError, match="重复"):
        import_ratings(b'{"schema":"one","schema":"two"}', REAL, CASES, {})

from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

from test_ml_run_compare import runs

from crypto_alpha.ml_run_compare import compare_runs
from crypto_alpha.ml_run_provenance import capture_environment, compare_environments


def test_capture_records_direct_source_and_lock_not_absolute_paths():
    actual = capture_environment()
    path = Path(find_spec("crypto_alpha.event_ml").origin)
    assert actual["sources"]["event_ml"] == sha256(path.read_bytes()).hexdigest()
    lock = path.parent.parent.parent / "uv.lock"
    assert actual["lock_sha256"] == sha256(lock.read_bytes()).hexdigest()
    assert not any("/" in str(v) or "\\" in str(v) for v in actual.values())


def test_environment_difference_does_not_change_common_event_scores():
    current, prior = runs()
    unchanged = compare_runs(current, prior)
    current["environment"] = capture_environment()
    prior["environment"] = deepcopy(current["environment"])
    prior["environment"]["sources"]["event_ml"] = "a" * 64
    compared = compare_runs(current, prior)
    assert unchanged["environment_comparison"]["status"] == "unavailable"
    assert compared["environment_comparison"]["status"] == "different"
    assert compared["environment_comparison"]["differences"] == ["sources.event_ml"]
    assert compared["scores"] == unchanged["scores"]


def test_invalid_or_incomplete_records_cannot_get_match_claim():
    env = capture_environment()
    env["lock_sha256"] = None
    assert compare_environments(env, env)["status"] == "partial_match"
    assert "lock_sha256" in compare_environments(env, env)["unknown_fields"]
    env["python"] = "/path/that/should/not/be-shown"
    assert compare_environments(env, env)["status"] == "unavailable"

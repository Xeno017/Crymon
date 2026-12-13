import hashlib
import json

from crypto_alpha.replay_export import serialize_replay
from crypto_alpha.workbench_input import prepare_workbench


def test_replay_export_is_stable_and_keeps_unobserved_cases():
    replay = prepare_workbench(None, None, "")
    ledger, source = replay.ledger, replay.source
    text = serialize_replay(ledger, source)
    bundle = json.loads(text)
    p = bundle["payload"]
    canonical = json.dumps(p, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == bundle["payload_sha256"]
    assert p["source"]["receipt_basis"] == "synthetic"
    assert p["source"]["receipt_provenance_verified"] is False
    assert p["research_only"] and not p["execution_claim"]
    assert len(p["events"]) == len(ledger["events"]) == 84
    assert sum(e["price_path"] is None for e in p["events"]) == 10
    assert p["events"][0]["price_path"] is None
    complete = next(e for e in p["events"] if e["price_path"] is not None)
    assert set(complete["price_path"]["net_proxy_by_one_way_bps"]) == {"10", "30"}
    replay.ledger["prepared_raw_candles"] = {"private_extension": "not copied"}
    assert serialize_replay(ledger, source) == text


def test_replay_review_matches_summary_and_rejects_changed_reports():
    import pytest

    from crypto_alpha.replay_export import review_replay

    replay = prepare_workbench(None, None, "")
    text = serialize_replay(replay.ledger, replay.source)
    reviewed = review_replay(text.encode())
    bundle = json.loads(text)
    assert reviewed["summary"] == bundle["payload"]["path_summary"]
    assert reviewed["events"] == 84

    payload = bundle["payload"]
    payload["events"].pop()
    with pytest.raises(ValueError, match="SHA-256"):
        review_replay(json.dumps(bundle).encode())
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    bundle["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    with pytest.raises(ValueError, match="摘要"):
        review_replay(json.dumps(bundle).encode())
    with pytest.raises(ValueError, match="重复"):
        review_replay(b'{"payload":{}, "payload":{}, "payload_sha256":""}')

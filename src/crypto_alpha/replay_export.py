"""Shareable research-only event ledger without raw candles or model outputs."""
from __future__ import annotations

import hashlib
import json
import re

from crypto_alpha.long_rebound import FEES, HOLD
from crypto_alpha.rebound_path_summary import summarize_paths

SCHEMA = "crymon_single_coin_replay_audit_v1"
EVENT_FIELDS = ("event_id", "shock_started_at", "detected_at", "research_arm",
                "scheduled_entry_at", "scheduled_exit_at", "outcome_receipt_at", "status",
                "range_low", "range_high", "width_bps", "abs_drift_bps",
                "shock_bps_signed", "break_bps")
PATH_FIELDS = ("entry_open_proxy", "exit_open_proxy", "price_bps", "net_proxy_by_one_way_bps",
               "mfe_bps", "mae_bps_signed", "first_10bp_close_minutes", "first_prior_range_close_minutes",
               "close_minutes_above_entry", "shock_to_range_recovery_ratio_best_close",
               "post_entry_low_below_shock_low", "downside_beyond_shock_low_bps_signed",
               "retest_shock_low_after_10bp_close")


MAX_REPLAY_AUDIT_BYTES = 8 * 1024**2


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode()


def _unique_pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 含重复字段")
    return obj


def review_replay(data: bytes) -> dict:
    """Check a report's internal consistency; never accept it as market data."""
    if len(data) > MAX_REPLAY_AUDIT_BYTES:
        raise ValueError("文件超过 8 MiB")
    try:
        bundle = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_pairs)
        if type(bundle) is not dict or set(bundle) != {"payload", "payload_sha256"}:
            raise ValueError("不是回放审计文件")
        payload = bundle["payload"]
        digest = hashlib.sha256(_canonical(payload)).hexdigest()
        if digest != bundle["payload_sha256"]:
            raise ValueError("内容 SHA-256 不匹配")
        if (type(payload) is not dict or payload.get("schema") != SCHEMA
                or payload.get("research_only") is not True or payload.get("execution_claim") is not False):
            raise ValueError("不支持的研究审计格式")
        if not isinstance(payload.get("symbol"), str) or not re.fullmatch(r"[A-Z0-9]{1,30}", payload["symbol"]):
            raise ValueError("无效币种代码")
        events = payload["events"]
        if not isinstance(events, list):
            raise ValueError("无效事件列表")
        ids = set()
        for event in events:
            if type(event) is not dict or set(event) != {*EVENT_FIELDS, "price_path"}:
                raise ValueError("无效事件字段")
            eid = event["event_id"]
            if not isinstance(eid, str) or not eid or eid in ids:
                raise ValueError("事件 ID 缺失或重复")
            ids.add(eid)
            path = event["price_path"]
            if path is not None and (type(path) is not dict or set(path) != set(PATH_FIELDS)):
                raise ValueError("无效价格路径字段")
        summary = summarize_paths({
            "study": payload["study"], "events": events, "holding_minutes": HOLD,
            "one_way_cost_assumptions_bps": list(FEES), "research_only": True, "execution_claim": False,
        })
        if _canonical(summary) != _canonical(payload["path_summary"]):
            raise ValueError("留存摘要与事件账本不一致")
        return {"symbol": payload["symbol"], "events": len(events), "summary": summary, "sha256": digest}
    except (KeyError, TypeError, OverflowError, RecursionError, UnicodeError) as exc:
        raise ValueError("无法读取回放审计的必要字段") from exc


def serialize_replay(ledger: dict, source: dict) -> str:
    data_audit = source["audit"] or {}
    payload = {
        "schema": SCHEMA, "symbol": ledger["symbol"], "as_of": ledger["as_of"],
        "detector": ledger["factor_id"], "study": ledger["study"],
        "research_only": True, "execution_claim": False,
        "source": {
            "kind": source["kind"], "receipt_basis": source["receipt_basis"],
            "receipt_provenance_verified": source["receipt_provenance_verified"],
            "archive_bundle_consistent": source["archive_bundle_consistent"],
            "input_sha256": source["sha256"], "fixture_id": source.get("fixture_id"),
            "audit_sha256": data_audit.get("audit_sha256"),
        },
        "path_summary": summarize_paths(ledger),
        "events": [
            {**{k: e[k] for k in EVENT_FIELDS},
             "price_path": {k: e["price_path"][k] for k in PATH_FIELDS} if e["price_path"] is not None else None}
            for e in ledger["events"]
        ],
    }
    encoded = _canonical(payload)
    return json.dumps({"payload": payload, "payload_sha256": hashlib.sha256(encoded).hexdigest()},
                      ensure_ascii=False, allow_nan=False, indent=2)

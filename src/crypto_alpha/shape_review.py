"""Import/export user-authored blind shape ratings; never consumes labels or prices."""
from __future__ import annotations

import json

SCHEMA = "crymon_shape_review_v1"
RATINGS = ("fits", "does_not_fit", "uncertain")
MAX_BYTES = 1_000_000


def _unique_object(pairs):
    value = {}
    for name, entry in pairs:
        if name in value:
            raise ValueError("标注文件有重复 JSON 字段")
        value[name] = entry
    return value


def _fingerprints(source: dict) -> dict:
    return {"input_sha256": source["sha256"], "fixture_id": source.get("fixture_id"),
            "audit_sha256": (source["audit"] or {}).get("audit_sha256")}


def export_ratings(source: dict, ratings: dict[str, str]) -> str:
    return json.dumps({"schema": SCHEMA, **_fingerprints(source),
                       "ratings": [{"case": k, "rating": v} for k, v in sorted(ratings.items())]},
                      ensure_ascii=False)


def import_ratings(raw: bytes, source: dict, known_cases: set[str], current: dict[str, str]) -> tuple[dict, int]:
    """Return a copy; invalid, out-of-scope or contradictory imports change nothing."""
    if len(raw) > MAX_BYTES:
        raise ValueError("标注文件超过 1 MB")
    try:
        r = json.loads(raw, object_pairs_hook=_unique_object)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("标注文件格式无效") from exc
    fingerprints = _fingerprints(source)
    if (not isinstance(r, dict) or set(r) != {"schema", "ratings", *fingerprints}
            or r.get("schema") != SCHEMA or not isinstance(r.get("ratings"), list)):
        raise ValueError("不是兼容的盲审标注文件")
    if any(r[k] != v for k, v in fingerprints.items()):
        raise ValueError("标注文件和当前回放的输入或归档审计不一致")
    pending = {}
    for item in r["ratings"]:
        if not isinstance(item, dict) or set(item) != {"case", "rating"}:
            raise ValueError("标注行格式无效")
        case, rating = item["case"], item["rating"]
        if (not isinstance(case, str) or case not in known_cases
                or case in pending or rating not in RATINGS):
            raise ValueError("案例不在当前回放、重复或标注值无效")
        if case in current and current[case] != rating:
            raise ValueError("有标注与当前版本冲突，未导入。请先在页面上核对")
        pending[case] = rating
    return {**current, **pending}, len(pending.keys() - current.keys())

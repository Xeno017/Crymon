"""Recompute descriptive, per-session tape activity, not completeness or P&L."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from itertools import pairwise
from pathlib import Path

SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
BIN_MS = 15_000
MAX_GAP_MS = 5_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ms(value):
    return int(datetime.fromisoformat(value).timestamp() * 1000)


def audit(folder):
    r = json.loads((folder / "receipt.json").read_text())
    raw = (folder / "raw.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == r["raw_sha256"], "hash mismatch")
    lines = raw.splitlines()
    require(len(lines) == r["raw_frames"], "frame count mismatch")
    require(r["subscribe_ack"] is True and r["bad_or_error"] == {}, "unhealthy receipt")
    start, end = ms(r["utc_start"]), ms(r["utc_end"])
    result = {s: Counter() for s in SYMS}
    trades, labels = defaultdict(list), defaultdict(set)
    agg_ids = set()
    ack = None
    last = start
    raw_force_count = 0
    for line in lines:
        frame = json.loads(line)
        utc = frame["received_ms"]
        require(type(utc) is int and last <= utc <= end, "invalid receipt chronology")
        last = utc
        m = json.loads(frame["data_raw"])
        if m.get("id") == 92 and "result" in m and m["result"] is None:
            require(ack is None, "duplicate ack")
            ack = utc
            continue
        require(ack is not None, "pre-ack message")
        o = m.get("data", m)
        require(-2000 <= utc - o["E"] <= 10000, "invalid lag")
        slot = utc // BIN_MS
        if o.get("e") == "aggTrade":
            sym, tid = o["s"], o["a"]
            require(sym in result and type(o["m"]) is bool, "bad trade identity")
            require(type(tid) is int and (sym, tid) not in agg_ids, "bad/repeated agg ID")
            agg_ids.add((sym, tid))
            trades[sym, slot].append(utc)
        elif o.get("e") == "forceOrder":
            q = o["o"]
            sym, side = q["s"], q["S"]
            require(sym in result and side in ("BUY", "SELL"), "bad force identity")
            if q["X"] == "FILLED":
                raw_force_count += 1
                labels[sym, slot].add(side)
        else:
            raise ValueError("unexpected event")
    require(ack is not None, "no raw ack")
    require(len(agg_ids) == r["trade_snapshots"], "trade count mismatch")
    require(raw_force_count == r["filled_force_snapshots"], "label count mismatch")
    for slot in range((ack + BIN_MS - 1) // BIN_MS, last // BIN_MS):
        lo, hi = slot * BIN_MS, (slot + 1) * BIN_MS
        for sym in SYMS:
            w = [lo, *trades[sym, slot], hi]
            if max(y - x for x, y in pairwise(w)) > MAX_GAP_MS:
                result[sym]["insufficient_trade_activity"] += 1
                continue
            f = labels[sym, slot]
            kind = ("visible_sell_label" if "SELL" in f else
                    "visible_buy_label_only" if f else "no_visible_filled_label")
            result[sym][kind] += 1
    return {"folder": folder.name, "start_utc": r["utc_start"], "end_utc": r["utc_end"],
            "raw_sha256": r["raw_sha256"], "raw_trade_count": len(agg_ids),
            "raw_filled_force_count": raw_force_count, "symbol_bins": result}


def main():
    for name in sys.argv[1:]:
        folder = Path(name)
        try:
            print(json.dumps(audit(folder), sort_keys=True))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(json.dumps({"folder": folder.name, "rejected": str(exc)}))


if __name__ == "__main__":
    main()

import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from audit_force_label_coverage import audit


def event(symbol, venue_time, n):
    return {"e": "aggTrade", "E": venue_time, "a": n, "m": True, "s": symbol}


class Coverage(unittest.TestCase):
    def check(self, duplicate=False, tamper=False, late=False, errors=False):
        rows = [(0, {"id": 92, "result": None})]
        rows += [(i, event("BTCUSDT", i, 1 if duplicate else i)) for i in [1000, 6000, 11000]]
        rows += [(100, event("SOLUSDT", 100, 1))]
        rows += [(14000, event("SOLUSDT", 14000, 2))]
        rows += [(15000, event("BTCUSDT", 15000, 15000))]
        rows += [(15001 if late else 10000,
                  {"E": 10000, "e": "forceOrder", "o": {"s": "BTCUSDT", "S": "SELL", "X": "FILLED"}})]
        data = "\n".join(json.dumps({"received_ms": t, "data_raw": json.dumps(x)})
                         for t, x in sorted(rows, key=lambda row: row[0])).encode()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            r = {"utc_start": datetime.fromtimestamp(0, UTC).isoformat(),
                 "utc_end": datetime.fromtimestamp(16, UTC).isoformat(),
                 "subscribe_ack": True, "bad_or_error": {"timeout": 1} if errors else {},
                 "raw_frames": len(rows), "trade_snapshots": 6, "filled_force_snapshots": 1,
                 "raw_sha256": hashlib.sha256(data).hexdigest()}
            (p / "receipt.json").write_text(json.dumps(r))
            (p / "raw.jsonl").write_bytes(data + (b"\n" if tamper else b""))
            return audit(p)["symbol_bins"]

    def test_separates_label_health_per_symbol(self):
        self.assertEqual(self.check(), {"BTCUSDT": {"visible_sell_label": 1},
                                       "ETHUSDT": {"insufficient_trade_activity": 1},
                                       "SOLUSDT": {"insufficient_trade_activity": 1}})

    def test_late_label_is_not_backfilled(self):
        self.assertEqual(self.check(late=True)["BTCUSDT"], {"no_visible_filled_label": 1})

    def test_receipt_excludes_connection_error(self):
        with self.assertRaisesRegex(ValueError, "unhealthy receipt"):
            self.check(errors=True)

    def test_repeated_trade_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "repeated agg ID"):
            self.check(duplicate=True)

    def test_bad_hash_rejected(self):
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.check(tamper=True)


if __name__ == "__main__":
    unittest.main()

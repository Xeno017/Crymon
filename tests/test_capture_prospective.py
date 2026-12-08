import hashlib

from capture_prospective_signal import capture_stem, get_json, parse_symbol


class Response:
    status_code = 200
    content = b'[{"ok":true}]'

    def raise_for_status(self):
        return None

    def json(self):
        return [{"ok": True}]


class Session:
    def get(self, url, params, timeout):
        assert url.endswith("/fapi/v1/klines")
        return Response()


def test_public_response_is_preserved_and_hashed(tmp_path):
    receipts = []
    rows, _ = get_json(Session(), "/fapi/v1/klines", {"symbol": "BTCUSDT"},
                       receipts, tmp_path)
    assert rows == [{"ok": True}]
    saved = (tmp_path / "BTCUSDT_klines.json").read_bytes()
    assert saved == Response.content
    assert receipts[0]["sha256"] == hashlib.sha256(saved).hexdigest()


def test_public_funding_interval_gap_is_rejected():
    from pandas import Timestamp
    import pytest

    bars = [[0, "1", "1", "1", "1", "0", 0, "100"]]
    events = [{"symbol": "BTCUSDT", "fundingTime": 0, "fundingRate": "0.01"},
              {"symbol": "BTCUSDT", "fundingTime": 13 * 3600000, "fundingRate": "0.01"}]
    with pytest.raises(ValueError, match="Unverified funding interval"):
        parse_symbol("BTCUSDT", bars, events, Timestamp("2026-12-05", tz="UTC"),
                     Timestamp("2026-12-05", tz="UTC"))


def test_missing_four_hour_event_cannot_look_like_legitimate_eight_hour_interval():
    from pandas import Timestamp
    import pytest

    events = [{"symbol": "BTCUSDT", "fundingTime": h * 3600000, "fundingRate": "0.01"}
              for h in (0, 4, 8, 16, 20)]
    with pytest.raises(ValueError, match="changed or event missing"):
        parse_symbol("BTCUSDT", [], events, Timestamp("2026-12-05", tz="UTC"),
                     Timestamp("2026-12-05", tz="UTC"))


def test_off_window_probe_does_not_consume_scheduled_daily_slot():
    from pandas import Timestamp

    early = capture_stem(Timestamp("2026-12-06T00:59:59.123456Z"))
    scheduled = capture_stem(Timestamp("2026-12-06T01:03:00Z"))
    late = capture_stem(Timestamp("2026-12-06T02:00:00Z"))
    assert early != scheduled != late
    assert scheduled == "20261206T010000Z"
    assert early.startswith("20261206T005959")
    assert late.startswith("20261206T020000")

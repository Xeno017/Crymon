import hashlib
import io
import zipfile

import pandas as pd

import download_derivatives
import research_derivatives


def test_daily_repair_fills_holes_without_overwriting_monthly(tmp_path, monkeypatch):
    monkeypatch.setattr(research_derivatives, "ROOT", tmp_path)
    folder = tmp_path / "data/derivatives/markPriceKlines"
    folder.mkdir(parents=True)
    monthly = pd.DataFrame({"open_time": [1704067200000], "open": [100.0]})
    daily = pd.DataFrame({"open_time": [1704067200000, 1704070800000], "open": [999.0, 101.0]})
    for name, frame in [("BTCUSDT-1h-2024-01.zip", monthly),
                        ("BTCUSDT-1h-2024-01-01.zip", daily)]:
        with zipfile.ZipFile(folder / name, "w") as archive:
            archive.writestr("test.csv", frame.to_csv(index=False))
    result = research_derivatives.load_kind("markPriceKlines", "2024-01", "2024-01")
    assert result.open.tolist() == [100.0, 101.0]


def test_checksum_mismatch_never_enters_verified_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(download_derivatives, "ROOT", tmp_path)
    monkeypatch.setattr(download_derivatives.time, "sleep", lambda seconds: None)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("test.csv", "open_time,open\n1704067200000,100\n")
    payload = buffer.getvalue()
    wrong = hashlib.sha256(b"different payload").hexdigest().encode() + b" test.zip"
    monkeypatch.setattr(download_derivatives, "urlopen", lambda url, timeout: io.BytesIO(
        wrong if url.endswith(".CHECKSUM") else payload))
    result = download_derivatives.download("BTCUSDT", "2024-01", "klines")
    assert result["status"] == "error"
    assert "Checksum mismatch" in result["error"]
    assert not list((tmp_path / "data").rglob("*.zip"))

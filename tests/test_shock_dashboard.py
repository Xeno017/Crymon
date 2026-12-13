from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys

import pytest
from test_single_coin_shock import CLI, minutes

from crypto_alpha.shock_dashboard import render_dashboard
from crypto_alpha.shock_ledger import outcome_ledger


def payload(html: str) -> dict:
    match = re.search(r'<script id="ledger-data" type="application/json">(.*?)</script>', html)
    assert match
    return json.loads(match[1])


def test_dashboard_escapes_script_delimiters_and_keeps_input_as_text():
    a = minutes()
    cutoff = a.available_at.iloc[-1]
    report = outcome_ledger(a, cutoff)
    report["symbol"] = "</script><script>alert(1)</script>"
    html = render_dashboard(report, receipt_basis="modeled")
    assert "</script><script>alert(1)</script>" not in html
    result = payload(html)
    assert result["symbol"] == report["symbol"]
    assert result["receipt_basis"] == "modeled"


def test_only_research_proxy_ledgers_can_render():
    with pytest.raises(ValueError, match="research-only"):
        render_dashboard({"recognize": "anything"})
    with pytest.raises(ValueError, match="price-proxy"):
        render_dashboard({"research_only": True, "scope": "single_coin"})


def test_cli_exports_actual_outcomes_hash_and_declines_overwrite(tmp_path):
    a = minutes()
    p = tmp_path / "inputs.parquet"
    dest = tmp_path / "report.html"
    a.to_parquet(p)
    cmd = [
        sys.executable, str(CLI), "shock-dashboard", "--minutes", str(p),
        "--as-of", a.available_at.iloc[-1].isoformat(), "--output", str(dest),
        "--receipt-basis", "modeled",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == str(dest)
    original = dest.read_text(encoding="utf-8")
    report = payload(original)
    assert report["input_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert report["receipt_basis"] == "modeled" and len(report["events"]) == 1
    assert report["events"][0]["outcome_status"] == "observed_price_proxy"
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode != 0 and dest.read_text(encoding="utf-8") == original


@pytest.fixture
def audited_minutes(tmp_path):
    from test_shock_inputs import archive, candle, manifest

    from crypto_alpha.shock_inputs import write_inputs

    t0, t1 = "2025-07-01T00:00:00", "2025-07-01T00:01:00"
    m = archive(tmp_path, "2025-07", [candle(t0), candle(t1)])
    d = archive(tmp_path, "2025-07-01", [candle(t0), candle(t1, px="101.0")])
    out = tmp_path / "audited"
    write_inputs(manifest(tmp_path, [m, d]), out)
    cmd = [
        sys.executable, str(CLI), "shock-dashboard", "--minutes", str(out / "minutes.parquet"),
        "--as-of", "2025-07-01T00:01:00Z", "--audit", str(out / "audit.json"),
        "--output", str(tmp_path / "verified.html"),
    ]
    return cmd, out / "audit.json", tmp_path / "verified.html"


def test_audited_export_uses_only_visible_minutes(audited_minutes):
    cmd, sidecar, dest = audited_minutes
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    result = payload(dest.read_text())
    audit = result["minute_audit"]
    assert result["receipt_basis"] == "modeled"
    assert result["minute_rows_as_of"] == audit["visible_minutes"] == audit["usable_minutes"] == 1
    assert audit["known_end_exclusive_utc"] == result["as_of"]
    assert audit["quality_counts"] == {"verified_agreement": 1}
    assert audit["audit_sha256"] == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert "sources" not in audit and "expected_minutes" not in audit


@pytest.mark.parametrize(("key", "value", "error"), [
    ("minutes_parquet_sha256", "0" * 64, "does not match"),
    ("end_exclusive_utc", "2025-07-03T00:00:00+00:00", "calendar clock"),
    ("usable_minutes", 2, "totals differ"),
    ("symbol", "ETHUSDT", "symbol differs"),
])
def test_audited_export_refuses_inconsistent_bundle(audited_minutes, key, value, error):
    cmd, sidecar, dest = audited_minutes
    bad = json.loads(sidecar.read_text())
    bad[key] = value
    sidecar.write_text(json.dumps(bad))
    completed = subprocess.run(cmd, capture_output=True, text=True)
    assert completed.returncode != 0 and error in completed.stderr and not dest.exists()


def test_audited_export_cannot_label_archive_receipts_as_observed(audited_minutes):
    cmd, _, dest = audited_minutes
    completed = subprocess.run([*cmd, "--receipt-basis", "recorded"], capture_output=True, text=True)
    assert completed.returncode != 0 and "modeled archive receipts" in completed.stderr
    assert not dest.exists()


def test_long_only_export_keeps_missing_path_as_null_and_never_shorts(tmp_path):
    import pandas as pd

    down, up = minutes(-1), minutes(1)
    down.loc[126, "usable"] = False
    for c in ("timestamp", "available_at"):
        up[c] += pd.Timedelta(days=1)
    src, dest = tmp_path / "btc.parquet", tmp_path / "long.html"
    pd.concat([down, up]).to_parquet(src)
    cmd = [
        sys.executable, str(CLI), "shock-dashboard", "--study", "long-only",
        "--minutes", str(src), "--as-of", up.available_at.iloc[-1].isoformat(),
        "--output", str(dest), "--receipt-basis", "modeled",
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    r = payload(dest.read_text())
    assert r["dashboard_id"] == "single_coin_long_dashboard_v1" and r["execution_claim"] is False
    assert r["receipt_basis"] == "modeled"
    evt, = r["events"]
    assert evt["direction"] == "down" and evt["status"] == "entry_proxy_unavailable"
    assert evt["price_path"] is None


def test_long_dashboard_refuses_unsafe_or_incompatible_ledger():
    from crypto_alpha.long_rebound import long_rebound_study
    from crypto_alpha.shock_dashboard import render_long_dashboard

    a = minutes()
    ledger = long_rebound_study(a, a.available_at.iloc[-1])
    with pytest.raises(ValueError, match="research-only"):
        render_long_dashboard({**ledger, "execution_claim": True})
    ledger["events"][0]["direction"] = "up"
    with pytest.raises(ValueError, match="down-break"):
        render_long_dashboard(ledger)

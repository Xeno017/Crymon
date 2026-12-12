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

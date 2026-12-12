"""Render a self-contained, read-only Factor Lab dashboard from audited outcomes."""
from __future__ import annotations

import json
from importlib.resources import files

DASHBOARD_ID = "single_coin_research_dashboard_v1"
RECEIPT_BASES = ("unspecified", "recorded", "modeled")


def render_dashboard(ledger: dict, receipt_basis: str = "unspecified") -> str:
    if receipt_basis not in RECEIPT_BASES:
        raise ValueError("Invalid receipt basis for dashboard")
    if ledger.get("research_only") is not True or ledger.get("scope") != "single_coin":
        raise ValueError("Expected a single-coin research-only ledger")
    outcome = ledger.get("outcome_ledger")
    if not isinstance(outcome, dict) or outcome.get("returns_are_execution_claims") is not False:
        raise ValueError("Expected the price-proxy outcome ledger")
    if not isinstance(ledger.get("events"), list):
        raise ValueError("Expected event rows")
    manifest = {**ledger, "dashboard_id": DASHBOARD_ID, "receipt_basis": receipt_basis}
    payload = json.dumps(manifest, ensure_ascii=False, allow_nan=False)
    # This goes inside an inert JSON script tag. Do not let any input terminate it.
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    template = files("crypto_alpha").joinpath("shock_dashboard.html").read_text(encoding="utf-8")
    return template.replace("__CRYMON_LEDGER_PAYLOAD__", payload, 1)

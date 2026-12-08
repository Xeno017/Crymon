"""One public-data snapshot; append evidence and abstain on any source failure.

Run after UTC00 close. No private API, account access or order routing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from crypto_alpha.monitor import funding_signal_snapshot
from research_derivatives import ROOT

BASE = "https://fapi.binance.com"


def capture_stem(started: pd.Timestamp) -> str:
    """Keep the scheduled daily slot free when an off-window probe abstains."""
    if started.tzinfo is None or started.utcoffset() != pd.Timedelta(0):
        raise ValueError("Capture start must be UTC")
    if started.hour == 1:
        return started.strftime("%Y%m%dT010000Z")
    return started.strftime("%Y%m%dT%H%M%S%fZ")


def get_json(session, endpoint, params, receipts, evidence_dir: Path, timeout=12):
    start = datetime.now(timezone.utc)
    response = session.get(BASE + endpoint, params=params, timeout=timeout)
    received = datetime.now(timezone.utc)
    payload = response.content
    name = f"{params['symbol']}_{endpoint.rsplit('/', 1)[-1]}.json"
    raw_path = evidence_dir / name
    raw_path.write_bytes(payload)
    receipts.append({"endpoint": endpoint, "params": params, "request_utc": start.isoformat(),
        "received_utc": received.isoformat(), "status_code": response.status_code,
        "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
        "evidence_file": name})
    response.raise_for_status()
    return response.json(), pd.Timestamp(received)


def parse_symbol(symbol, kline_rows, funding_rows, bars_received, funding_received):
    bars = []
    for row in kline_rows:
        if len(row) < 8:
            raise ValueError(f"Short kline response: {symbol}")
        bars.append({"symbol": symbol, "open_time": pd.to_datetime(int(row[0]), unit="ms", utc=True),
            "received_time": bars_received, "quote_volume": float(row[7]), "close": float(row[4])})
    # Historical funding endpoint gives settlement time and rate. Interval is
    # inferred from adjacent observed settlements; unexplained gaps abort.
    events = []
    previous = None
    observed_interval = None
    for row in sorted(funding_rows, key=lambda x: int(x["fundingTime"])):
        stamp = pd.to_datetime(int(row["fundingTime"]), unit="ms", utc=True)
        if row["symbol"] != symbol:
            raise ValueError(f"Funding symbol mismatch: {symbol}")
        if previous is not None:
            hours = (stamp - previous) / pd.Timedelta(hours=1)
            if not 0 < hours <= 12:
                raise ValueError(f"Unverified funding interval: {symbol}, {hours}")
            if observed_interval is not None and abs(hours - observed_interval) > 1 / 60:
                raise ValueError(f"Funding interval changed or event missing: {symbol}, {hours}")
            observed_interval = hours
            events.append({"symbol": symbol, "event_time": stamp, "received_time": funding_received,
                           "rate": float(row["fundingRate"]), "interval_hours": hours})
        previous = stamp
    return bars, events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=12)
    args = parser.parse_args()
    request_started = pd.Timestamp.now(tz="UTC")
    config = json.loads((ROOT / "config/prospective_signal_protocol.json").read_text())
    if config["status"] != "frozen_before_new_prospective_records":
        raise ValueError("Prospective protocol not frozen")
    symbols = json.loads((ROOT / "config/research.json").read_text())["symbols"]
    protocol_sha = hashlib.sha256((ROOT / "config/prospective_signal_protocol.json").read_bytes()).hexdigest()
    versions = ROOT / "config/protocol_versions"
    versions.mkdir(parents=True, exist_ok=True)
    version_path = versions / f"{protocol_sha}.json"
    if not version_path.exists():
        version_path.write_bytes((ROOT / "config/prospective_signal_protocol.json").read_bytes())
    if hashlib.sha256(version_path.read_bytes()).hexdigest() != protocol_sha:
        raise ValueError("Stored prospective protocol version changed")
    destination = ROOT / "outputs/prospective"
    destination.mkdir(parents=True, exist_ok=True)
    stem = capture_stem(request_started)
    record_path = destination / f"{stem}.json"
    evidence_dir = ROOT / "data/prospective" / stem
    if record_path.exists() or evidence_dir.exists():
        raise FileExistsError("A capture for this date already exists; preserve the first observation")
    evidence_dir.mkdir(parents=True)
    receipts, bars, events, failures = [], [], [], []
    session = requests.Session()
    start_ms = int((request_started - pd.Timedelta(days=9)).timestamp() * 1000)
    end_ms = int(request_started.timestamp() * 1000)
    for symbol in symbols if request_started.hour == 1 else []:
        try:
            k, kt = get_json(session, "/fapi/v1/klines", {"symbol": symbol, "interval": "1h",
                "startTime": start_ms, "endTime": end_ms, "limit": 250}, receipts, evidence_dir, args.timeout)
            f, ft = get_json(session, "/fapi/v1/fundingRate", {"symbol": symbol,
                "startTime": start_ms, "endTime": end_ms, "limit": 1000}, receipts, evidence_dir, args.timeout)
            b, e = parse_symbol(symbol, k, f, kt, ft)
            bars.extend(b)
            events.extend(e)
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            failures.append({"symbol": symbol, "error": str(exc)[:300]})
        time.sleep(0.08)
    now = pd.Timestamp.now(tz="UTC")
    # Hour00 bar closes at01:00 UTC. A50-symbol download may take minutes;
    # only a signal finalized within the01:00-02:00 window can target02:00.
    outside_window = now.hour != 1 or request_started.hour != 1 or now.date() != request_started.date()
    if failures or outside_window:
        snapshot = {"decision_time": now.isoformat(), "status": "abstain",
            "reason": "outside_01utc_capture_window" if outside_window else "source_fetch_or_integrity_failure",
            "failed_symbols": len(failures),
            "observed_assets": 0, "scores": {}, "target_weights": {}}
    else:
        snapshot = funding_signal_snapshot(pd.DataFrame(events), pd.DataFrame(bars), now, symbols)
    record = {"captured_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_sha, "snapshot": snapshot, "receipts": receipts, "failures": failures,
        "source": "Binance public USD-M REST; funding interval inferred only from adjacent observed settlement times",
        "limitations": "one-off receipt timestamps, not historical publication proof; paper targets only; no order routing"}
    record_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"path": str(record_path), "status": snapshot["status"],
                      "reason": snapshot["reason"], "failed_symbols": len(failures)}), flush=True)


if __name__ == "__main__":
    main()

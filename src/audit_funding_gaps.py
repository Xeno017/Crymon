"""Cross-check suspicious funding gaps against the official history endpoint."""
from __future__ import annotations

import hashlib
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from research_derivatives import ROOT, load_kind


def main():
    raw = load_kind("fundingRate", "2025-12", "2026-11")
    folder = ROOT / "data/derivatives/funding_api"
    folder.mkdir(exist_ok=True)
    records = []
    for symbol, events in raw.groupby("symbol"):
        gap = events.index.to_series().diff() / pd.Timedelta(hours=1)
        previous_interval = events.funding_interval_hours.shift(1)
        expected = pd.concat([previous_interval, events.funding_interval_hours], axis=1).max(axis=1)
        suspect = gap > expected + 1 / 60
        for timestamp in events.index[suspect]:
            day = timestamp.floor("D")
            params = {"symbol": symbol, "startTime": int(day.timestamp() * 1000),
                      "endTime": int((day + pd.Timedelta(days=1)).timestamp() * 1000) - 1,
                      "limit": 1000}
            url = "https://fapi.binance.com/fapi/v1/fundingRate?" + urlencode(params)
            filename = folder / f"{symbol}-{day.strftime('%Y-%m-%d')}.json"
            record = {"symbol": symbol, "gap_end": timestamp.isoformat(), "gap_hours": gap.loc[timestamp],
                      "declared_hours": expected.loc[timestamp], "url": url}
            try:
                payload = filename.read_bytes() if filename.exists() else urlopen(url, timeout=30).read()
                api_rows = json.loads(payload)
                if not isinstance(api_rows, list):
                    raise ValueError(f"Unexpected API response: {api_rows}")
                filename.write_bytes(payload)
                record["status"] = "api_observed"
                record["sha256"] = hashlib.sha256(payload).hexdigest()
                times = pd.to_datetime([r["fundingTime"] for r in api_rows], unit="ms", utc=True)
                archived_hours = set(events.loc[(events.index >= day) &
                    (events.index < day + pd.Timedelta(days=1))].index.floor("h"))
                additions = [r for t, r in zip(times, api_rows) if t.floor("h") not in archived_hours]
                record["additional_events"] = len(additions)
                record["additional_times"] = ",".join(str(r["fundingTime"]) for r in additions)
            except (HTTPError, URLError, TimeoutError, ValueError) as error:
                record["status"] = "crosscheck_unavailable"
                record["error"] = str(error)
            records.append(record)
            print(record, flush=True)
    pd.DataFrame(records).to_csv(ROOT / "outputs/funding_gap_crosscheck.csv", index=False)


if __name__ == "__main__":
    main()

"""Build a small, real-data dashboard sample from verified local research outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVENT_SOURCE = ROOT / "outputs" / "rebound_expansion_events.csv.gz"
PANEL_SOURCE = ROOT / "data" / "research_panel.csv.gz"
RESULTS = ROOT / "docs" / "results"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not EVENT_SOURCE.is_file() or not PANEL_SOURCE.is_file():
        raise FileNotFoundError("Generate the rebound event table and research panel first")
    RESULTS.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENT_SOURCE, parse_dates=["event_time"])
    events["event_time"] = pd.to_datetime(events.event_time, utc=True)
    event_target = RESULTS / "rebound_expansion_events.csv.gz"
    events.to_csv(event_target, index=False, compression="gzip")

    symbols = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
               "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT"}
    candidates = events.loc[events.symbol.isin(symbols) & events.year.isin([2024, 2025])]
    selected_indices = candidates.groupby(["symbol", "year"], sort=True).apply(
        lambda group: group.index[len(group) // 2])
    selected = events.loc[selected_indices.to_numpy()]
    # Keep source event keys separate because the selected rows are only for chart examples.
    keys = selected.reset_index(drop=True)[["symbol", "event_time", "year", "direction"]]
    windows = [(r.symbol, r.event_time - pd.Timedelta(hours=48),
                r.event_time + pd.Timedelta(hours=72), r.event_time)
               for r in keys.itertuples(index=False)]
    pieces = []
    for chunk in pd.read_csv(PANEL_SOURCE, compression="gzip", chunksize=250_000,
                             usecols=["timestamp", "symbol", "open", "high", "low", "close",
                                      "quote_volume"]):
        chunk["timestamp"] = pd.to_datetime(chunk.timestamp, utc=True, errors="coerce")
        keep = pd.Series(False, index=chunk.index)
        for symbol, start, end, event_time in windows:
            keep |= chunk.symbol.eq(symbol) & chunk.timestamp.between(start, end)
        if keep.any():
            part = chunk.loc[keep].copy()
            for symbol, start, end, event_time in windows:
                mask = part.symbol.eq(symbol) & part.timestamp.between(start, end)
                part.loc[mask, "sample_event_time"] = event_time.isoformat()
            pieces.append(part)
    if not pieces:
        raise ValueError("No selected event bars were present in the cached panel")
    bars = pd.concat(pieces, ignore_index=True).drop_duplicates(
        ["timestamp", "symbol", "sample_event_time"])
    bars.to_csv(RESULTS / "rebound_event_bar_sample.csv.gz", index=False, compression="gzip")
    manifest = {
        "status": "verified local-derived sample",
        "event_source": "Binance USD-M hourly klines; event definitions and matching in rebound_expansion_protocol.json",
        "event_rows": len(events), "selected_chart_events": len(keys), "sample_hourly_bars": len(bars),
        "event_table_sha256": sha256(event_target),
        "bar_sample_sha256": sha256(RESULTS / "rebound_event_bar_sample.csv.gz"),
        "source_event_archive_table_sha256": sha256(EVENT_SOURCE),
        "source_research_panel_sha256": sha256(PANEL_SOURCE),
        "selection": "middle dated event for each available 2024-2025 year/symbol among BTC, ETH, BNB, SOL, XRP, ADA, DOGE, AVAX and LINK; selected from symbols present in the bundled 20-asset hourly panel",
        "limitations": "UI sample is not a replacement for full local data; chart samples cover selected events only. No DEX, liquidation or historical trading-status evidence is implied.",
    }
    (RESULTS / "dashboard_sample_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["event_rows", "selected_chart_events",
                                                "sample_hourly_bars", "event_table_sha256",
                                                "bar_sample_sha256"]}, indent=2))


if __name__ == "__main__":
    main()

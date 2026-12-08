from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

from crypto_alpha.factors import FACTOR_COLUMNS, build_research_panel
from crypto_alpha.research import evaluate_factors

ROOT = Path(__file__).resolve().parents[1]
RAW_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "number_of_trades", "taker_buy_volume",
    "taker_buy_quote_volume", "ignore",
]


def load_cached_archives(data_dir: Path) -> pd.DataFrame:
    frames = []
    for archive_path in sorted(data_dir.glob("*USDT_1h_*.zip")):
        symbol = archive_path.name.split("_", 1)[0]
        with zipfile.ZipFile(archive_path) as archive:
            csv_name = next(name for name in archive.namelist() if name.endswith(".csv"))
            frame = pd.read_csv(archive.open(csv_name), header=None, names=RAW_COLUMNS)
        unit = "us" if frame["open_time"].iloc[0] > 10**14 else "ms"
        for column in RAW_COLUMNS:
            if column != "ignore":
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["timestamp"] = pd.to_datetime(frame["open_time"], unit=unit, utc=True)
        frame = frame.set_index("timestamp").drop(columns=["open_time", "close_time", "ignore"])
        frame["symbol"] = symbol
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No cached Binance archives found in {data_dir}")
    return pd.concat(frames).sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Point-in-time cross-sectional factor research")
    parser.add_argument("--input", help="Optional prebuilt Parquet panel; defaults to cached archives")
    parser.add_argument("--config", default=str(ROOT / "config" / "research.json"))
    args = parser.parse_args()
    input_path = Path(args.input) if args.input else None
    output_dir = ROOT / "outputs"
    data_dir = ROOT / "data"
    output_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    if input_path is None:
        raw = load_cached_archives(data_dir)
    else:
        raw = pd.read_parquet(input_path)
    raw.index.name = "timestamp"
    panel = build_research_panel(raw)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    horizons = tuple(config["forward_horizons_hours"])

    split_masks = {
        "development": panel.index <= pd.Timestamp(config["development_end"]),
        "validation": (
            (panel.index > pd.Timestamp(config["development_end"]))
            & (panel.index <= pd.Timestamp(config["validation_end"]))
        ),
        "test": (
            (panel.index > pd.Timestamp(config["validation_end"]))
            & (panel.index <= pd.Timestamp(config["test_end"]))
        ),
    }
    split_summaries = {}
    split_ic_series = []
    for split, mask in split_masks.items():
        split_summary, split_ic = evaluate_factors(panel.loc[mask], FACTOR_COLUMNS, horizons)
        split_summary.insert(0, "split", split)
        split_ic.insert(0, "split", split)
        split_summaries[split] = split_summary
        split_ic_series.append(split_ic)
        split_summary.to_csv(output_dir / f"factor_summary_{split}.csv", index=False)
    summary = pd.concat(split_summaries.values(), ignore_index=True)
    ic_series = pd.concat(split_ic_series, ignore_index=True)

    panel_path = data_dir / "research_panel.csv.gz"
    summary_path = output_dir / "factor_summary_all_splits.csv"
    ic_path = output_dir / "factor_ic_timeseries.csv.gz"
    chart_path = output_dir / "factor_decay.png"
    metadata_path = output_dir / "research_metadata.json"
    panel.to_csv(panel_path, compression="gzip")
    summary.to_csv(summary_path, index=False)
    ic_series.to_csv(ic_path, index=False, compression="gzip")

    development_summary = split_summaries["development"]
    decay = development_summary.pivot(index="factor", columns="horizon_hours", values="mean_rank_ic")
    decay = decay.reindex(decay[4].abs().sort_values(ascending=False).index)
    chart_created = False
    try:
        import matplotlib.pyplot as plt

        ax = decay.plot(kind="bar", figsize=(15, 7), width=0.82)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Cross-sectional Rank IC Decay (exploratory sample)")
        ax.set_ylabel("Mean Rank IC")
        ax.set_xlabel("Factor")
        ax.legend(title="Forward horizon (hours)")
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(chart_path, dpi=160)
        plt.close()
        chart_created = True
    except ModuleNotFoundError:
        pass

    metadata = {
        "input": str(input_path) if input_path else "cached Binance monthly archives",
        "rows": len(panel),
        "symbols": sorted(panel["symbol"].unique().tolist()),
        "start": panel.index.min().isoformat(),
        "end": panel.index.max().isoformat(),
        "split_rows": {name: int(mask.sum()) for name, mask in split_masks.items()},
        "execution_assumption": "signal at close(t), enter at open(t+1), exit at open(t+1+horizon)",
        "warning": "The fixed 20-asset universe remains conditional on surviving assets.",
        "chart_created": chart_created,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nSaved: {summary_path}\nSaved: {panel_path}\nSaved: {ic_path}")


if __name__ == "__main__":
    main()

"""Build an offline, dependency-free view from versioned diagnostic outputs."""
import json
from pathlib import Path

import pandas as pd

from recovery_card import CARD
from recovery_events import OUT, RESULTS, ROOT

TARGET = ROOT / "docs/RECOVERY_LAB.html"
EVENTS = RESULTS / "december_events.csv.gz"


def export():
    x = pd.read_parquet(OUT / "december.parquet")
    fields = json.loads(CARD.read_text())["range"]["fields"]
    z = x.loc[x["range"].notna(), ["decision", "sample", "symbol", *fields, "baseline", "range", "adverse"]]
    if z.duplicated(["symbol", "decision"]).any() or not z.symbol.str.fullmatch("[A-Z0-9]+USDT").all():
        raise ValueError("Invalid identity")
    z.sort_values(["decision", "symbol"]).to_csv(EVENTS, index=False, compression={"method": "gzip", "mtime": 0})


def render():
    x = pd.read_csv(EVENTS, parse_dates=["decision"])
    x["decision"] = x.decision.dt.strftime("%m-%d %H:%M")
    def records(frame):
        return json.loads(frame.to_json(orient="records", double_precision=14))
    peers = pd.read_csv(RESULTS / "peers.csv")
    control = pd.read_csv(RESULTS / "control.csv")
    data = dict(cut=json.loads(CARD.read_text())["range"]["cutoff"],
                events=records(x[["decision", "sample", "symbol", "baseline", "range", "adverse", "range_ratio"]]),
                peers=records(peers[peers.period == "later"]),
                controls=records(control[control.period == "later"]),
                costs=records(pd.read_csv(RESULTS / "plain_window_costs.csv")),
                simple=records(pd.read_csv(RESULTS / "plain_comparison.csv")),
                legacy=records(pd.read_csv(RESULTS / "legacy.csv")),
                account=records(pd.read_csv(RESULTS / "account.csv")),
                boundary=records(pd.read_csv(RESULTS / "boundary.csv")),
                older=records(pd.read_csv(RESULTS / "legacy_window_costs.csv")),
                prior=records(pd.read_csv(RESULTS / "prior.csv")),
                sizing=records(pd.read_csv(RESULTS / "sizing.csv")))
    html = (ROOT / "dashboard/recovery.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    TARGET.write_text(html.replace("/*PAYLOAD*/", payload), encoding="utf-8")
    print(TARGET, Path(TARGET).stat().st_size)


if __name__ == "__main__":
    export()
    render()

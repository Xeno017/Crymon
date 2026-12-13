"""Exercise the Workbench's real local training button, output and stale-state guard."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest

from crypto_alpha.replay_export import serialize_replay
from crypto_alpha.shape_review import export_ratings

ROOT = Path(__file__).resolve().parents[1]


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "src/crymon_workbench.py"), default_timeout=60).run()


def _metric(app: AppTest, label: str) -> str:
    metric, = [m for m in app.metric if m.label == label]
    return metric.value


def _archive_prepare_and_replay() -> None:
    name = "BTCUSDT-1m-2025-07.zip"
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr(name.removesuffix(".zip") + ".csv",
                   "1751328000000000,100,101,99,100,1,1751328059999999,100,1,0.5,50,0\n")
    contents = archive.getvalue()
    uploads = []
    for filename, payload in ((name, contents),
                              (name+".CHECKSUM", f"{hashlib.sha256(contents).hexdigest()}  {name}\n".encode())):
        f = BytesIO(payload)
        f.name, f.size = filename, len(payload)
        uploads.append(f)
    app = _app()
    with patch("streamlit.file_uploader", return_value=uploads):
        app.checkbox(key="archive_prepare_mode").check().run()
        app.text_input[0].set_value("2025-07-01")
        app.text_input[1].set_value("2025-07-02")
        app.run().button(key="prepare_archive").click().run()
        assert not app.exception and not app.error
        app.button(key="open_prepared_replay").click().run()
    app.button(key="replay_events").click().run()
    assert not app.exception and not app.error
    _, replay = app.session_state["crymon_replay"]
    assert replay.source["archive_bundle_consistent"]
    assert not replay.source["receipt_provenance_verified"]
    assert replay.source["audit"]["usable_minutes"] == 1


def _replay_without_ml() -> None:
    assert importlib.util.find_spec("xgboost") is None
    assert importlib.util.find_spec("sklearn") is None
    _archive_prepare_and_replay()
    app = _app()
    app.button(key="replay_events").click().run()
    assert not app.exception and not app.error
    _, replay = app.session_state["crymon_replay"]
    assert len(replay.ledger["events"]) == 84 and replay.source["kind"] == "synthetic"
    assert any(h.value == "横盘→冲击识别窗口" for h in app.subheader)
    assert _metric(app, "路径完整 / 事件总数") == "56 / 63"
    assert "crymon_training" not in app.session_state
    standalone = _app()
    saved_replay = serialize_replay(replay.ledger, replay.source).encode()
    with patch("streamlit.file_uploader", return_value=BytesIO(saved_replay)):
        standalone.checkbox(key="saved_replay_mode").check().run()
    assert not standalone.exception and not standalone.error
    assert "共 84 个事件" in standalone.success[0].value and len(standalone.dataframe) == 2
    assert "crymon_replay" not in standalone.session_state and "crymon_training" not in standalone.session_state
    with patch("streamlit.file_uploader", return_value=BytesIO(saved_replay.replace(b"payload_sha256", b"payload_sha25x"))):
        standalone.run()
    assert len(standalone.error) == 1 and not standalone.success and not standalone.dataframe
    assert any("下载回放事件审计" in el.proto.label for el in app.get("download_button"))
    [tab for tab in app.tabs if tab.label == "Event Explorer"][0].selectbox[-1].select_index(0).run()
    chart, = app.get("vega_lite_chart")
    spec = json.loads(chart.proto.spec)
    assert {layer["mark"]["type"] for layer in spec["layer"]} == {"rect", "line", "point", "rule"}
    app.button(key="train_models").click().run()
    assert not app.exception and len(app.error) == 1 and "现有回放仍可用" in app.error[0].value
    assert app.session_state["crymon_replay"][1] is replay and "crymon_training" not in app.session_state
    assert _metric(app, "路径完整 / 事件总数") == "56 / 63"
    app.checkbox(key="blind_review").check().run()
    assert not app.tabs and not app.dataframe
    chart, = app.get("vega_lite_chart")
    assert "分钟结束 UTC" not in chart.proto.spec and "入场" not in chart.proto.spec
    vote, = [r for r in app.radio if r.label == "形态判断"]
    save, = [b for b in app.button if b.label == "保存标注"]
    vote.set_value("fits")
    save.click()
    app.run()
    assert not app.exception and len(app.session_state["shape_votes"][1]) == 1
    assert "crymon_training" not in app.session_state
    export, = app.get("download_button")
    assert export.proto.label == "下载形态标注 JSON"
    payload = export_ratings(replay.source, app.session_state["shape_votes"][1]).encode()
    resumed = _app()
    resumed.checkbox(key="blind_review").check().run()
    resumed.button(key="replay_events").click().run()
    # Streamlit's test API does not expose file transfer; stub only file bytes.
    with patch("streamlit.file_uploader", return_value=BytesIO(payload)):
        resumed.run()
        resumed.button(key="import_shape_votes").click().run()
    assert not resumed.exception and resumed.session_state["shape_votes"][1] == app.session_state["shape_votes"][1]
    print(json.dumps({"synthetic_formed": 84, "replay_without_ml": True,
                      "failed_fit_keeps_replay": True, "blind_vote_without_outcomes": True, "blind_review_resume": True}))


def _train() -> None:
    app = _app()
    assert not app.exception and not app.error
    app.button(key="replay_events").click().run()
    key, replay = app.session_state["crymon_replay"]
    app.button(key="train_models").click().run()
    assert not app.exception and not app.error
    assert app.session_state["crymon_replay"][1] is replay
    audit = app.session_state["crymon_training"]
    assert audit["source"]["kind"] == "synthetic" and key[1] is None
    assert len(replay.ledger["events"]) == 84 and len(audit["predictions"]) == 84
    assert len(audit["metrics"]["all"]["brier"]) == 3
    assert _metric(app, "同样本可比较评分") == "39"
    assert [t.label for t in app.tabs] == ["Event Explorer", "Path & Cost", "ML Lab", "Data Audit", "Run Compare"]
    assert audit["coverage"]["scored"] == 39
    by_fold = audit["fold_performance"]["groups"]["all"]
    assert sum(r["comparable"] for r in by_fold["folds"]) == 39
    assert any(e.label == "分时段留出表现" for e in app.expander)
    reliability = audit["reliability"]["groups"]["all"]
    assert reliability["events"] == 39 and reliability["status"] == "insufficient_coverage"
    assert any("可靠性样本不足" in x.value for x in app.info)
    assert audit["coverage"]["predicted_without_label"] == 5
    assert audit["coverage"]["labeled_without_prediction"] == 35
    assert audit["coverage"]["neither"] == 5
    assert audit["metrics"]["all"]["predicted"] == 44
    # An edited cutoff removes both old results, including the reusable replay.
    app.text_input(key="cutoff_text").set_value("2025-03-05T23:00:00Z").run()
    assert not app.metric and "crymon_replay" not in app.session_state and "crymon_training" not in app.session_state
    app.button(key="train_models").click().run()
    assert not app.exception and not app.error
    assert _metric(app, "同样本可比较评分") == "0"
    assert any("没有达到条件" in x.value for x in app.warning)
    rich = AppTest.from_string("""
from crymon_workbench import _reliability_view
from crypto_alpha.event_ml import MODELS
from crypto_alpha.reliability import reliability_report
rows = [{"arm":"long_calm_break", "label":i%2, "test_fold_utc":str(i//30),
         "p":dict.fromkeys(MODELS, (.15,.35,.65,.85)[i//30])} for i in range(120)]
_reliability_view(reliability_report(rows, MODELS), "all")
""").run()
    assert not rich.exception and len(rich.dataframe) == 1
    rates = rich.dataframe[0].value["实际正例比例"].dropna().tolist()
    assert rates == [0.5] * 12
    print(json.dumps({"synthetic_formed": 84, "synthetic_labeled": 74, "synthetic_comparable": 39,
                      "trained_folds": sum(f["status"] == "trained" for f in audit["folds"]),
                      "verified": ["train button", "three models", "same-label Brier",
                                   "stale cutoff hidden", "insufficient labels surfaced", "reliability floor and table"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true")
    if parser.parse_args().replay_only:
        _replay_without_ml()
    else:
        _train()

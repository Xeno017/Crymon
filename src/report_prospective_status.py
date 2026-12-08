"""Local read-only status page for independently verified capture records."""
from __future__ import annotations

import html
import json

import pandas as pd

from research_derivatives import ROOT
from verify_prospective_capture import verify


def main():
    folder = ROOT / "outputs/prospective"
    rows = []
    for path in sorted(folder.glob("*.json")):
        try:
            checked = verify(path)
            record = json.loads(path.read_text(encoding="utf-8"))
            snapshot = record["snapshot"]
            rows.append({"day_utc": path.stem[:8], "decision_utc": snapshot["decision_time"],
                "status": snapshot["status"], "reason": snapshot["reason"],
                "observed_assets": snapshot["observed_assets"],
                "responses_verified": checked["checked_responses"],
                "failed_symbols": len(record["failures"]), "record": path.name,
                "integrity": "verified"})
        except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
            rows.append({"day_utc": path.stem[:8], "decision_utc": "", "status": "invalid",
                "reason": str(exc)[:180], "observed_assets": 0, "responses_verified": 0,
                "failed_symbols": 0, "record": path.name, "integrity": "failed"})
    columns = ["day_utc", "decision_utc", "status", "reason", "observed_assets",
               "responses_verified", "failed_symbols", "record", "integrity"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(ROOT / "outputs/prospective_status.csv", index=False)
    if not frame.empty:
        rendered = frame.sort_values("day_utc", ascending=False).to_html(index=False, escape=True)
        signals = int(frame.status.eq("signal").sum())
        abstentions = int(frame.status.eq("abstain").sum())
        failures = int(frame.integrity.eq("failed").sum())
    else:
        rendered, signals, abstentions, failures = "<p>尚无采集记录。</p>", 0, 0, 0
    title = html.escape("前瞻信号采集状态")
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.7 system-ui;max-width:1250px;margin:36px auto;padding:20px;color:#234}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ddd;padding:8px}}
.note{{background:#fff2d6;padding:16px}}</style>
<h1>{title}</h1><p class="note">本地只读状态页，按需重新生成。成功信号数：{signals}；弃权数：{abstentions}；证据核验失败数：{failures}。历史回测不能填充这里的前瞻记录。</p>
{rendered}<p>每条记录使用其当时协议版本与保存的公开响应重新核验。信号不是交易指令；尚无定时采集或实时纸面成交服务。</p></html>'''
    (ROOT / "outputs/prospective_status.html").write_text(page, encoding="utf-8")
    print(json.dumps({"records": len(frame), "signals": signals, "abstentions": abstentions,
                      "integrity_failures": failures}), flush=True)


if __name__ == "__main__":
    main()

"""Local-only Streamlit workbench for Crymon's single-coin rebound research."""
from __future__ import annotations

import hashlib
import json

import altair as alt
import pandas as pd
import streamlit as st

from crypto_alpha.event_price_view import blind_shape_window, event_price_window
from crypto_alpha.ml_run_compare import compare_export
from crypto_alpha.rebound_path_summary import summarize_paths
from crypto_alpha.replay_export import review_replay, serialize_replay
from crypto_alpha.shape_review import export_ratings, import_ratings
from crypto_alpha.workbench_ingest import MAX_COMPRESSED, MAX_FILES, prepare_archive_uploads
from crypto_alpha.workbench_input import prepare_workbench, train_workbench

DEMO = "合成示例（不代表行情）"
OWN = "上传单币分钟 Parquet"
PREPARED = "使用本次已校验归档"
STATUS = {
    "observed_price_proxy": "路径完整", "awaiting_entry_clock": "待入场观察",
    "awaiting_exit_clock": "待退出观察", "entry_proxy_unavailable": "入场价不可用",
    "exit_proxy_unavailable": "退出价不可用", "price_path_incomplete": "中间路径缺失",
}
GROUPS = {"all": "全部", "calm": "横盘下破", "ordinary_control": "普通下破对照"}
ARMS = {"long_calm_break": GROUPS["calm"], "long_non_calm_control": GROUPS["ordinary_control"]}
DISPLAY_MODELS = {"historical_base_rate": "历史正例频率", "logistic": "Logistic", "xgboost": "XGBoost"}


def _rows(ledger: dict, group: str, status: str) -> tuple[list[dict], list[dict]]:
    out, events = [], []
    for row in ledger["events"]:
        if group != "all" and ARMS[row["research_arm"]] != GROUPS[group]:
            continue
        if status != "all" and row["status"] != status:
            continue
        path = row["price_path"] or {}
        events.append(row)
        out.append({"决策 UTC": row["detected_at"], "组别": ARMS[row["research_arm"]],
                    "状态": STATUS[row["status"]], "MFE bp": path.get("mfe_bps"),
                    "MAE bp": path.get("mae_bps_signed"), "回原区间（分钟）":
                    path.get("first_prior_range_close_minutes")})
    return out, events


def _event_view(ledger: dict, prepared) -> None:
    group = st.selectbox("事件组别", options=list(GROUPS), format_func=GROUPS.get)
    status = st.selectbox("事件状态", options=["all", *STATUS],
                          format_func=lambda k: "全部" if k == "all" else STATUS[k])
    rows, events = _rows(ledger, group, status)
    st.caption(f"匹配 {len(rows)} 个；没有已形成事件时不模拟持仓。")
    if rows:
        st.dataframe(rows, hide_index=True)
        by_id = {e["event_id"]: e for e in events}
        pick = st.selectbox("查看单次事件价格路径", options=list(by_id), index=None,
                            format_func=lambda eid: by_id[eid]["detected_at"],
                            key=f"event_price_pick_{group}_{status}")
        if pick in by_id:
            _price_view(prepared, by_id[pick])


def _price_view(prepared, event: dict) -> None:
    frame = event_price_window(prepared, event)
    start = pd.Timestamp(event["shock_started_at"])
    offsets = pd.DataFrame({
        "时点": ["冲击开始", "实际识别时点", "计划入场", "计划退出"],
        "分钟": [0, *[(pd.Timestamp(event[k]) - start).total_seconds()/60
                      for k in ("detected_at", "scheduled_entry_at", "scheduled_exit_at")]],
    })
    band = pd.DataFrame({"下沿": [event["range_low"]], "上沿": [event["range_high"]]})
    x = alt.X("距冲击开始分钟:Q", scale=alt.Scale(domain=[-120, 37]))
    labels = ["分钟结束 UTC:N", "收盘价:Q"]
    prices = alt.Chart(frame.loc[frame["收盘价"].notna()]).encode(x=x, y=alt.Y("收盘价:Q", scale=alt.Scale(zero=False)))
    range_band = alt.Chart(band).mark_rect(color="#7181a8", opacity=.15).encode(
        y=alt.Y("下沿:Q", title="收盘价", scale=alt.Scale(zero=False)), y2="上沿:Q")
    times = alt.Chart(offsets).mark_rule(strokeDash=[3, 3]).encode(
        x="分钟:Q", color=alt.Color("时点:N", legend=alt.Legend(orient="bottom")), tooltip=["时点", "分钟"])
    st.altair_chart((range_band + prices.mark_line().encode(detail="连续区段:N", tooltip=labels)
                    + prices.mark_point(size=10).encode(tooltip=labels) + times).properties(height=300))
    counts = frame["状态"].value_counts()
    st.caption("按可见的分钟收盘价绘图；缺口不连线。区间为冲击前高低点，虚线入退出是计划时点，不是成交。")
    st.caption(" · ".join(f"{s} {n}" for s, n in counts.items()))
    with st.expander("查看逐分钟时点与缺口"):
        st.dataframe(frame.drop(columns="连续区段"), hide_index=True)


SHAPE_LABELS = {
    "fits": "符合：先较平稳、后突然下破",
    "does_not_fit": "不符合",
    "uncertain": "不确定",
}


def _blind_review(replay, context) -> None:
    st.subheader("形态盲审")
    st.caption("只看冲击前两小时与五分钟冲击，不显示日期、机器所属组、后续价格、收益或预测。"
               "标注不进入模型，也不会改动事件规则。")
    cases = {hashlib.sha256(e["event_id"].encode()).hexdigest(): e for e in replay.ledger["events"]}
    if not cases:
        st.info("截至选定时间没有已形成的下破事件。")
        return
    saved_context, saved = st.session_state.get("shape_votes", (None, {}))
    saved = saved if saved_context == context else {}
    prior_file = st.file_uploader("继续此前标注（可选）", type="json", key="shape_ratings_upload")
    if st.button("导入标注", disabled=prior_file is None, key="import_shape_votes"):
        try:
            saved, added = import_ratings(prior_file.getvalue(), replay.source, set(cases), saved)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            st.session_state["shape_votes"] = (context, saved)
            st.success(f"新增 {added} 条标注。")
    ordered = sorted(cases)
    selected = st.selectbox("案例", options=ordered,
                            format_func=lambda case: f"案例 {case[:10]}", key="blind_shape_case")
    if selected not in cases:
        return
    frame = blind_shape_window(replay.prepared, cases[selected])
    points = frame.loc[frame["相对冲击前收盘 bp"].notna()]
    prices = alt.Chart(points).encode(
        x=alt.X("距冲击开始分钟:Q", scale=alt.Scale(domain=[-120, 5])),
        y=alt.Y("相对冲击前收盘 bp:Q", scale=alt.Scale(zero=False)),
    )
    start = alt.Chart(pd.DataFrame({"距冲击开始分钟": [0]})).mark_rule(strokeDash=[4, 3]).encode(
        x="距冲击开始分钟:Q")
    st.altair_chart((prices.mark_line().encode(detail="连续区段:N") + prices.mark_point(size=10) + start)
                    .properties(height=300))
    st.caption("虚线是冲击开始。价格用冲击前最后一分钟收盘作基准，缺失数据不连线。")
    form_key = f"shape_review_{selected}"
    with st.form(form_key):
        choices = list(SHAPE_LABELS)
        prior = saved.get(selected)
        rating = st.radio("形态判断", choices, format_func=SHAPE_LABELS.get,
                          index=choices.index(prior) if prior in choices else None)
        if st.form_submit_button("保存标注") and rating is not None:
            saved[selected] = rating
            st.session_state["shape_votes"] = (context, saved)
    st.caption(f"本次已标注 {len(saved)} / {len(cases)}")
    if saved:
        st.download_button("下载形态标注 JSON", export_ratings(replay.source, saved),
                           file_name="crymon-shape-review.json", mime="application/json")


def _path_cost_view(ledger: dict) -> None:
    report = summarize_paths(ledger)
    st.caption("30 分钟只做多价格代理：按开盘价模拟出入场，不考虑成交概率、市场冲击或实际滑点。"
               "这不是模型策略收益，也不是配对对照。")
    arm = st.selectbox("价格路径组", options=list(ARMS), format_func=ARMS.get)
    group = report["groups"][arm]
    st.metric("路径完整 / 事件总数", f"{group['complete']} / {group['formed']}")
    st.dataframe([{"状态": STATUS[k], "事件": v} for k, v in group["status_counts"].items()], hide_index=True)
    if not group["complete"]:
        st.info("无完整路径，不展示收益代理；不可用不计 0。")
        return
    if group["complete"] < 10:
        st.warning("完整路径不足 10 个；以下只描述已观察个案。")
    st.dataframe([{"单边成本假设 bp": row["one_way_bps"], "同一批完整路径": row["observed"],
                   "正收益代理数": row["positive"], "均值 bp": row["mean_bps"],
                   "中位数 bp": row["median_bps"], "最差 bp": row["worst_bps"]}
                  for row in group["scenario_scores"]], hide_index=True)
    st.caption(f"回到原区间 {group['prior_range_reentries']} / {group['complete']}；"
               f"最大有利变动中位数 {group['median_mfe_bps']:.2f} bp，"
               f"最大不利变动中位数 {group['median_mae_bps_signed']:.2f} bp。")
    if group["median_minutes_for_observed_reentry"] is not None:
        st.caption(f"仅在确实回区间的事件里，耗时中位数 {group['median_minutes_for_observed_reentry']:g} 分钟。")


def _model_view(result: dict) -> None:
    group = st.selectbox("评分组别", options=list(GROUPS), format_func=GROUPS.get)
    counts = result["metrics"][group]
    st.metric("同样本可比较评分", counts["comparable"])
    st.caption(f"此组 {counts['formed']} 个已形成决策，{counts['labeled']} 个有标签，"
               f"{counts['predicted']} 个有滚动预测。只在三个模型都有预测且标签可用的同一批事件评分。")
    if counts["brier"]:
        st.dataframe([{"模型": DISPLAY_MODELS[k], "Brier（越低越好）": v}
                      for k, v in counts["brier"].items()], hide_index=True)
    else:
        st.warning("没有达到条件的共同评分样本。训练样本不足或结果未观测不记为 0。")
    with st.expander("分时段留出表现"):
        _fold_view(result["fold_performance"], group)
    with st.expander("留出段概率可靠性诊断"):
        _reliability_view(result["reliability"], group)
    with st.expander("滚动验证折与训练样本"):
        st.caption("同一180天窗口：按训练时可用标签拟合。后来收到及截至回放仍缺失的标签仅用于复查，"
                   "从不参与该时段训练。缺额按条件分别列出，不相加。")
        st.dataframe([{
            "留出窗口 UTC": f["test_from_utc"], "历史决策数": f["prior_decisions_in_lookback"],
            "训练正例": f["train_positive"], "训练负例": f["train_negative"],
            "训练后才收到": f["labels_not_known_at_fit"], "回放结束仍缺标签": f["labels_unavailable_as_of"],
            "还差总标签": f["training_shortfall"]["min_total"],
            "还差正例": f["training_shortfall"]["min_positive"],
            "还差负例": f["training_shortfall"]["min_negative"],
            "已拟合": f["status"] == "trained",
        } for f in result["folds"]], hide_index=True)
    with st.expander("逐事件预测和缺失记录"):
        predictions = []
        for row in result["predictions"]:
            if group != "all" and ARMS[row["arm"]] != GROUPS[group]:
                continue
            predictions.append({"事件": row["event_id"], "决策 UTC": row["decision_utc"],
                                "标签": row["label"], "状态": STATUS[row["status"]],
                                **{DISPLAY_MODELS[label]: row["p"].get(label) for label in DISPLAY_MODELS}})
        st.dataframe(predictions, hide_index=True)


def _fold_view(report: dict, group: str) -> None:
    section = report["groups"][group]
    if section["folds"]:
        st.dataframe([{"UTC 起点": f["from_utc"], "UTC 终点（不含）": f["to_exclusive_utc"],
                       "训练完成": f["training_status"] == "trained", "已形成": f["formed"],
                       "有标签": f["labeled"], "有预测": f["predicted"], "共同评分样本": f["comparable"],
                       "实际正例比例": f["positive_rate"],
                       **{DISPLAY_MODELS[m] + " Brier": f["brier"].get(m) for m in DISPLAY_MODELS}}
                      for f in section["folds"]], hide_index=True)
    st.caption(f"每段至少 {report['min_shared_per_fold']} 个共同样本才显示 Brier。"
               "所有时段和缺失仍留在表里；不补零。")
    if section["equal_fold_brier"]:
        st.dataframe([{"模型": DISPLAY_MODELS[m], "各可评分时段等权 Brier": b}
                      for m, b in section["equal_fold_brier"].items()], hide_index=True)
        st.caption("等权按时段平均，不是全样本汇总；不证明独立性、时序稳定或实盘收益。")
    else:
        st.info(f"仅 {section['scored_folds']} 个时段达到门槛；"
                f"至少 {report['min_comparable_folds']} 个才显示等权时段评分。")


def _reliability_view(report: dict, group: str) -> None:
    data = report["groups"][group]
    rules = report["policy"]
    st.caption(f"同批已评分 {data['events']} 例；正例 {data['positives']}，负例 {data['negatives']}，"
               f"覆盖 {data['folds']} 个评分折。这里看预测概率与实际比例，不重新校准模型。")
    if data["gate_failures"]:
        st.info(f"可靠性样本不足：至少 {rules['min_events']} 例、每类 {rules['min_per_class']} 例、"
                f"{rules['min_folds']} 个评分折才展示分箱。")
        return
    rows = []
    for model, bins in data["models"].items():
        for groupbin in bins["bins"]:
            end = "]" if groupbin["last_bin_upper_inclusive"] else ")"
            band = f"[{groupbin['lower']:.1f}, {groupbin['upper']:.1f}{end}"
            rows.append({"模型": DISPLAY_MODELS[model], "概率档": band, "样本数": groupbin["n"],
                         "平均预测概率": groupbin["mean_probability"],
                         "实际正例比例": groupbin["observed_positive_rate"]})
    st.dataframe(rows, hide_index=True)
    st.caption(f"单档少于 {rules['min_per_bin']} 例，或模型只有一个合格概率档时，不展示比例。"
               "描述性诊断不证明样本独立、概率可泛化或策略盈利。")


def _quality_view(replay, result: dict | None) -> None:
    source = replay.source
    if source["archive_bundle_consistent"]:
        st.success("归档校验一致：文件、分钟网格与原因总数已核对。不是实收时钟凭证。")
        audit = source["audit"]
        st.caption(f"截止时点 {audit['usable_minutes']} / {audit['visible_minutes']} 分钟可用；接收时间为模拟。")
        reason = {"verified_agreement": "月日档吻合", "verified_monthly_only": "仅月档",
                  "verified_daily_only": "仅日档", "cross_source_conflict": "月日档冲突",
                  "missing_minute": "缺失分钟", "invalid_archive_bar": "原始K线无效"}
        st.dataframe([{"数据质量": reason[k], "分钟": v} for k, v in audit["quality_counts"].items()],
                     hide_index=True)
        st.code(audit["audit_sha256"], language=None)
    elif source["kind"] != "synthetic":
        st.warning("未附归档审计，无法核对来源；接收时间依据未确认。")
    else:
        st.caption("合成数据，不代表交易所行情。")
    st.caption(f"可见输入 {source['minute_rows_as_of']} 分钟，"
               f"{source['unusable_minutes_as_of']} 分钟不可用于回放。")
    windows = replay.ledger["window_coverage"]
    st.subheader("横盘→冲击识别窗口")
    st.caption(f"已可见分钟范围内有 {windows['expected']} 个完整边界的候选窗口。"
               "每个窗口需 120 分钟前窗和 5 分钟冲击；忽略首尾拼不成整窗的部分。")
    st.dataframe([{"窗口状态": title, "窗口": windows[k]} for k, title in (
        ("incomplete", "缺失、不可用或截止时尚未收到"),
        ("complete_but_late", "资料齐全，但错过原决策时限"),
        ("ready", "在时限前齐全，可识别"),
    )], hide_index=True)
    st.caption("可识别不等于触发信号。重叠窗口不是独立样本；未覆盖的时段不算没有事件。")
    with st.expander("查看按时窗口为何形成或没有形成事件"):
        funnel = replay.ledger["decision_funnel"]
        st.dataframe([{"判定": title, "窗口": funnel[k]} for k, title in (
            ("no_range_break", "未通过冲击幅度、开盘区间或收盘越界"),
            ("unclassified_range", "已突破，但既不满足横盘也不满足普通对照"),
            ("cooldown", "满足形态，但同向冷却期内"),
            ("formed_down", "形成下破事件"),
            ("formed_up", "形成上破事件（仅计数，不进入多头账本）"),
        )], hide_index=True)
    if result is None:
        st.info("尚未训练；数据审计可先独立查看。")
        return
    coverage = result["coverage"]
    st.subheader("全部已形成决策的评分去向")
    st.dataframe([{"分组": desc, "决策": coverage[key]} for key, desc in [
        ("scored", "可共同评分"), ("predicted_without_label", "有预测，未观测结果"),
        ("labeled_without_prediction", "有结果，未产生完整预测"), ("neither", "无结果也无完整预测"),
    ]], hide_index=True)
    st.caption("四类互斥，合计等于全部已形成决策。不完整结果不会变成负样本。")
    with st.expander("训练复现信息"):
        st.caption("记录回放截止时刻、输入与审计摘要、依赖版本和代码摘要；不含路径或凭据。"
                   "锁文件摘要不证明环境按锁文件安装。")
        st.json({"截止时刻": result["as_of"], "输入 SHA-256": source["sha256"],
                 "归档审计 SHA-256": (source["audit"] or {}).get("audit_sha256"),
                 "合成夹具": source.get("fixture_id"), "运行环境": result["environment"]},
                expanded=False)


def _compare_view(result: dict) -> None:
    st.caption("只比较同一数据、同一研究设置和同一折中的已观测事件；不重新训练，不比较实盘收益。")
    prior = st.file_uploader("上一次从工作台下载的审计 JSON", type="json", key="prior_run")
    if prior is None:
        return
    try:
        comparison = compare_export(result, prior.getvalue())
    except (ValueError, TypeError, UnicodeError) as exc:
        st.warning(f"这两个报告不能直接比较：{exc}")
        return
    st.caption(f"重叠决策 {comparison['shared_decisions']}；共同评分 {comparison['comparable']}；"
               f"仅本次 {comparison['only_current']}，仅上次 {comparison['only_prior']}。")
    if comparison["scores"]:
        st.dataframe([{"模型": DISPLAY_MODELS[s["model"]], "本次 Brier": s["current_brier"],
                       "上次 Brier": s["prior_brier"], "差值（本次减上次）": s["change"],
                       "最大概率变化": s["max_absolute_probability_change"]} for s in comparison["scores"]],
                     hide_index=True)
    else:
        st.info("没有共同评分事件；不展示模型差值。")
    environment = comparison["environment_comparison"]
    if environment["status"] == "different":
        st.warning("两次记录的代码或运行环境有差异：" + "、".join(environment["differences"]))
    elif environment["status"] == "reported_match":
        st.caption("已记录的代码、锁文件和运行环境一致；不保证跨机器逐位相同。")
    else:
        st.caption("环境记录不完整，不能判断两次运行环境是否一致。")
    st.caption("报告文件 SHA-256 只标识文件，不验证训练步骤或档案真实性。")
    st.code(comparison["prior_report_sha256"], language=None)


def _session_replay(context, payload, audit, cutoff, inputs_ready, blind_review):
    cached = st.session_state.get("crymon_replay")
    if cached is not None and cached[0] != context:
        st.session_state.pop("crymon_replay", None)
        st.session_state.pop("crymon_training", None)
        cached = None
    left, right = st.columns(2)
    replay_pressed = left.button("只回放事件", disabled=not inputs_ready, key="replay_events")
    train_pressed = not blind_review and right.button("训练模型" if cached else "回放并训练", type="primary",
                                                     disabled=not inputs_ready, key="train_models")
    if replay_pressed or train_pressed and cached is None:
        st.session_state.pop("crymon_replay", None)
        st.session_state.pop("crymon_training", None)
        cached = None
        try:
            with st.spinner("读取并核对数据，回放价格事件…"):
                cached = (context, prepare_workbench(payload, audit, cutoff))
                st.session_state["crymon_replay"] = cached
        except (ImportError, AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            st.error(f"回放未完成：{exc}")
    if train_pressed and cached is not None:
        st.session_state.pop("crymon_training", None)
        try:
            with st.spinner("在已回放的事件内逐折训练…"):
                st.session_state["crymon_training"] = train_workbench(cached[1])
        except ImportError:
            st.error("缺少模型训练依赖。请安装 .[workbench,research-ml]。现有回放仍可用。")
        except (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            st.error(f"训练未完成；现有回放仍可用：{exc}")
    return (cached[1], st.session_state.get("crymon_training")) if cached is not None else (None, None)


def _open_prepared_replay() -> None:
    st.session_state["archive_prepare_mode"] = False
    st.session_state["source_mode"] = PREPARED


def _prepare_view() -> None:
    st.subheader("准备单币历史输入")
    st.caption("上传 Binance 现货 1 分钟归档 ZIP 与对应 .CHECKSUM。只在本机核对并导出，"
               "不会联网下载。校验吻合不代表来源被独立认证；接收时刻是模拟。")
    uploaded = st.file_uploader("ZIP 与对应 .CHECKSUM（可多选）", accept_multiple_files=True,
                                key="archive_prepare_inputs")
    left, right = st.columns(2)
    start = left.text_input("起始 UTC 日期（含）", placeholder="2025-07-01").strip()
    end = right.text_input("结束 UTC 日期（不含）", placeholder="2025-08-01").strip()
    if not uploaded:
        st.session_state.pop("archive_prepared", None)
        return
    if len(uploaded) > MAX_FILES or sum(f.size for f in uploaded) > MAX_COMPRESSED:
        st.session_state.pop("archive_prepared", None)
        st.warning("最多 16 对文件，合计最多 48 MiB。")
        return
    data = [(x.name, x.getvalue()) for x in uploaded]
    key = (start, end, tuple(sorted((name, hashlib.sha256(raw).hexdigest()) for name, raw in data)))
    cached = st.session_state.get("archive_prepared")
    if cached is not None and cached[0] != key:
        st.session_state.pop("archive_prepared", None)
    if st.button("校验归档并生成", type="primary", disabled=not start or not end, key="prepare_archive"):
        st.session_state.pop("archive_prepared", None)
        try:
            with st.spinner("核对档案和覆盖…"):
                st.session_state["archive_prepared"] = (key, prepare_archive_uploads(data, start, end))
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            st.error(f"没有生成可用文件：{exc}")
    saved = st.session_state.get("archive_prepared")
    if saved is None or saved[0] != key:
        return
    _, out = saved
    report = out.diagnostics
    st.caption(f"可用 {report['usable_minutes']} / {report['expected_minutes']} 分钟；未接到或冲突的分钟不会填补。")
    st.download_button("下载 minutes.parquet", out.parquet, "minutes.parquet", "application/octet-stream")
    st.download_button("下载 audit.json", out.audit_json, "audit.json", "application/json")
    st.button("用这组数据直接回放", key="open_prepared_replay", on_click=_open_prepared_replay)
    st.caption("可直接回放，或下载两份以备其他会话使用。")


def _saved_replay_view() -> None:
    st.subheader("回放审计复查")
    st.caption("独立复查既有回放文件，无需原始分钟行情或机器学习依赖。"
               "摘要核对只证明文件内部一致。不认证数据来源，也不能作为训练输入。")
    report = st.file_uploader("选择回放事件审计 JSON", type="json", key="saved_replay_report")
    if report is None:
        return
    try:
        reviewed = review_replay(report.getvalue())
    except ValueError as exc:
        st.error(f"回放审计无法通过：{exc}")
        return
    st.success(f"摘要已按事件重算且一致：{reviewed['symbol']}，共 {reviewed['events']} 个事件。")
    st.dataframe([
        {"组别": ARMS[arm], "状态": STATUS[state], "事件数": count}
        for arm, group in reviewed["summary"]["groups"].items()
        for state, count in group["status_counts"].items()
    ], hide_index=True)
    st.dataframe([
        {"组别": ARMS[arm], "单边成本 bp": scenario["one_way_bps"],
         "完整路径": scenario["observed"], "平均价格收益代理 bp": scenario["mean_bps"]}
        for arm, group in reviewed["summary"]["groups"].items()
        for scenario in group["scenario_scores"]
    ], hide_index=True)
    st.code(reviewed["sha256"], language=None)


def main() -> None:
    st.set_page_config(page_title="Crymon · 单币研究工作台", layout="wide")
    st.title("Crymon · 单币研究工作台")
    st.caption("仅研究。训练只在本机运行，不交易，不推断实盘收益。")
    if st.checkbox("复查已导出的回放审计", key="saved_replay_mode"):
        _saved_replay_view()
        return
    if st.checkbox("准备 Binance 归档数据", key="archive_prepare_mode"):
        _prepare_view()
        return
    blind_review = st.checkbox("形态盲审：隐藏事后结果", key="blind_review")
    prepared_cache = st.session_state.get("archive_prepared")
    choices = [DEMO, OWN] + ([PREPARED] if prepared_cache is not None else [])
    if st.session_state.get("source_mode") not in choices:
        st.session_state["source_mode"] = DEMO
    mode = st.radio("数据来源", choices, horizontal=True, key="source_mode")
    uploaded = st.file_uploader("选择经 shock-prepare 导出的分钟 Parquet", type="parquet") if mode == OWN else None
    sidecar = st.file_uploader("配套 audit.json（可选）", type="json") if mode == OWN else None
    cutoff = st.text_input("回放截止时间（带 UTC 偏移，留空用最后接收时间）", key="cutoff_text").strip()
    if mode == PREPARED and prepared_cache is not None:
        bundle = prepared_cache[1]
        file_bytes, audit_bytes = bundle.parquet, bundle.audit_json
        st.caption(f"本次校验：{bundle.diagnostics['symbol']}，"
                   f"{bundle.diagnostics['usable_minutes']} / {bundle.diagnostics['expected_minutes']} 分钟可用。")
    else:
        file_bytes = uploaded.getvalue() if uploaded is not None else None
        audit_bytes = sidecar.getvalue() if sidecar is not None else None
    digest = hashlib.sha256(file_bytes).hexdigest() if file_bytes is not None else None
    audit_digest = hashlib.sha256(audit_bytes).hexdigest() if audit_bytes is not None else None
    context = (mode, digest, cutoff, audit_digest)
    replay, result = _session_replay(context, file_bytes, audit_bytes, cutoff,
                                     mode == DEMO or file_bytes is not None, blind_review)
    if replay is None:
        st.info("选好数据和截止时间后，点「只回放事件」。" if blind_review
                else "选好数据和截止时间后，可先回放价格事件，也可直接回放并训练。")
        return
    ledger, prepared = replay.ledger, replay.prepared
    if mode == DEMO:
        st.warning("合成示例：数字只能验证流程，不代表模型在市场上有效。")
    elif replay.source["archive_bundle_consistent"]:
        st.info("归档审计通过；模拟接收时间的历史回放不等于前瞻。")
    else:
        st.warning("上传文件的接收时钟和出处未经此页面独立验证；历史回放不等于前瞻。")
    if blind_review:
        _blind_review(replay, context)
        return
    st.caption(f"{ledger['symbol']} · 截至 {ledger['as_of']} · 形成 {len(ledger['events'])} 个下破事件")
    overview, paths, models, quality, compare = st.tabs(
        ["Event Explorer", "Path & Cost", "ML Lab", "Data Audit", "Run Compare"])
    with overview:
        _event_view(ledger, prepared)
    with paths:
        _path_cost_view(ledger)
        st.download_button("下载回放事件审计 JSON（无需训练）", serialize_replay(ledger, replay.source),
                           file_name="crymon-replay-audit.json", mime="application/json")
    with models:
        st.caption("标签：30 分钟净价格代理 > 0，假设单边成本 10 bp。"
                   "仅用决策时可见特征；训练标签须在该折起点前收到。"
                   "参数固定、无调参；Brier 不是收益、滑点或成交证据。")
        if result is None:
            st.info("点上方「训练模型」生成基准、Logistic 和 XGBoost 的滚动预测。")
        else:
            _model_view(result)
    with quality:
        _quality_view(replay, result)
    with compare:
        if result is None:
            st.info("先训练本次回放，才能对比旧报告。")
        else:
            _compare_view(result)
    if result is not None:
        st.download_button("下载训练与预测审计 JSON", json.dumps(result, ensure_ascii=False, allow_nan=False),
                           file_name="crymon-ml-audit.json", mime="application/json")


if __name__ == "__main__":
    main()

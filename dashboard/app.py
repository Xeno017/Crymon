"""Crymon Quant Research Terminal: inspect verified local research artifacts."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from crypto_alpha.factor_library import factor_catalog  # noqa: E402
from dashboard import data_access as data  # noqa: E402
from dashboard.registry import list_experiments, record_experiment  # noqa: E402

st.set_page_config(page_title="Crymon | Quant Research Terminal", page_icon="◈",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp { background: #080d16; color: #e6edf7; font-family: 'Segoe UI', sans-serif; }
[data-testid="stSidebar"] { background: #0b111c; border-right: 1px solid #1c2a3b; }
[data-testid="stMetric"] { background: linear-gradient(145deg,#111b29,#0d1520); border: 1px solid #1d2b3c; padding: 18px 20px; border-radius: 12px; }
[data-testid="stMetricLabel"] { color: #92a3b9; }
h1,h2,h3 { letter-spacing: -.035em; }
.eyebrow { color:#45d6b0; font: 500 12px Consolas,monospace; letter-spacing:.16em; text-transform:uppercase; }
.muted { color:#93a2b6; font-size: .9rem; }
.status-pill { display:inline-block; padding:4px 9px; border:1px solid #34516a; border-radius:20px; color:#9bd9ce; font:12px 'DM Mono',monospace; }
div[data-testid="stDataFrame"] { border: 1px solid #1d2b3c; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_events():
    return data.load_events()


@st.cache_data(show_spinner=False)
def cached_rebound_summary():
    return data.load_rebound_summary()


@st.cache_data(show_spinner=False)
def cached_patterns():
    return data.load_patterns()


@st.cache_data(show_spinner=False)
def cached_probability():
    return data.load_probability()


@st.cache_data(show_spinner=False)
def cached_factor_ic():
    return data.load_factor_ic()


@st.cache_data(show_spinner=False)
def cached_new_factors():
    return data.load_new_factor_families()


@st.cache_data(show_spinner=False)
def cached_panel(symbol: str, start: pd.Timestamp, end: pd.Timestamp):
    return data.load_research_panel(symbol, start, end)


def heading(kicker: str, title: str, description: str) -> None:
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="muted">{description}</div>', unsafe_allow_html=True)


def pct(value, digits=2):
    return "—" if pd.isna(value) else f"{value * 100:+.{digits}f}%"


def overview_page():
    heading("CRYMON / RESEARCH ENVIRONMENT", "Research overview",
            "一个由真实历史数据和审计结果驱动的研究工作台。这里展示研究状态，不生成实时交易建议。")
    events = cached_events()
    factors = cached_factor_ic()
    artifacts = data.result_inventory()
    exp_count = len(list_experiments())
    fixed = events.loc[events.cohort.eq("fixed50")] if not events.empty else events
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("研究事件", f"{len(events):,}" if not events.empty else "未接入")
    k2.metric("覆盖资产", f"{events.symbol.nunique()}" if not events.empty else "—")
    k3.metric("因子检验行", f"{len(factors):,}" if not factors.empty else "—")
    k4.metric("本地实验记录", str(exp_count))

    st.subheader("研究状态")
    a, b = st.columns([1.2, 1])
    with a:
        if not fixed.empty:
            sample = fixed.loc[fixed.direction.eq("uptrend_dip")].groupby("year").agg(
                events=("symbol", "size"), mean_excess=("excess", "mean"),
                low=("excess", "min"), high=("excess", "max")).reset_index()
            fig = px.bar(sample, x="year", y="mean_excess", text=sample.mean_excess.map(pct),
                         title="急跌反弹：事件均值与匹配对照的差值",
                         labels={"year": "年份", "mean_excess": "超额收益（24h）"},
                         color_discrete_sequence=["#48d6b2"])
            fig.add_hline(y=0, line_color="#71839a", line_width=1)
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=55,b=15))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("历史匹配事件的描述统计；不含手续费、资金费率和实际成交冲击。")
        else:
            st.info("尚无反弹事件文件。运行研究脚本生成事件数据后，此处会自动读取。")
    with b:
        st.markdown("#### 当前研究判断")
        st.markdown("""
**反弹规则：尚未验证为稳定因子。** 固定 50 个币的 2024 年匹配超额为正，
2025 和 2026 年转负；已检查的七特征概率模型也未能跨年迁移。

**极端山寨币：** 期货上市后的历史路径不能覆盖 DEX 上市前涨幅；样本为回顾性案例。

**机器学习：** 作为基准检验，暂未带来可迁移的反弹预测能力。
""")
        st.markdown('<span class="status-pill">LOCAL RESEARCH DATA</span>', unsafe_allow_html=True)
        st.caption("本地缓存文件；没有实时行情订阅，也不会发送订单。")

    st.subheader("数据与结果接入")
    if artifacts.empty:
        st.info("结果文件尚未生成。")
    else:
        st.dataframe(artifacts, hide_index=True, use_container_width=True,
                     column_config={"available": st.column_config.CheckboxColumn("可用")})


def market_page():
    heading("UNIVERSE / ASSET DISCOVERY", "Market & universe explorer",
            "浏览已归档的合约资产、历史截面快照与极端涨幅案例；逐日历史可交易资格尚未被完整证实。")
    coverage = data.load_usdt_archive_coverage()
    if not coverage.empty:
        st.subheader("USDT 永续合约小时数据 · 2023–2026")
        st.dataframe(coverage, hide_index=True, use_container_width=True)
        st.caption("已核验归档和 K 线内容。2026 年截至 11 月；正成交额仅说明归档中有成交，不代表任一小时都有可执行的进出场。")
    paths = data.load_altcoin_paths()
    screen = data.load_2024_screen()
    inventory = data.load_universe_inventory()
    if not paths.empty:
        paths["peak_day"] = pd.to_datetime(paths.peak_day, utc=True, errors="coerce")
        paths["trough_day"] = pd.to_datetime(paths.trough_day, utc=True, errors="coerce")
        symbols = sorted(paths.symbol.dropna().unique())
        chosen = st.multiselect("币种", symbols, default=symbols[:12], key="market_symbols")
        minimum = st.slider("上市后最大谷底至峰值倍数", 1.0, 40.0, 1.0, 1.0)
        view = paths.loc[paths.symbol.isin(chosen) &
                         paths.max_trough_to_peak_multiple.ge(minimum)].copy()
        view = view.sort_values("max_trough_to_peak_multiple", ascending=False)
        st.subheader("2024–2026 极端路径案例")
        st.dataframe(view, hide_index=True, use_container_width=True,
                     column_config={"max_trough_to_peak_multiple": st.column_config.NumberColumn("峰谷倍数", format="%.2fx"),
                                    "next30d_min_vs_peak": st.column_config.NumberColumn("峰后30日最大回撤", format="percent"),
                                    "trough_day": st.column_config.DatetimeColumn("谷底 UTC"),
                                    "peak_day": st.column_config.DatetimeColumn("峰值 UTC")})
        if not view.empty:
            fig = px.scatter(view, x="trough_day", y="max_trough_to_peak_multiple",
                             size="peak_day_quote_usdt", color="symbol", hover_name="symbol",
                             title="历史合约上市后谷底至峰值路径",
                             labels={"trough_day": "谷底日期", "max_trough_to_peak_multiple": "倍数"})
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        st.caption("倍数按连续活跃及成交额门槛后的日收盘价计算，使用事后谷底，不能视为可实现收益。")
    if not screen.empty:
        with st.expander("2024 年宽口径合约筛选"):
            st.dataframe(screen.sort_values("max_trough_to_peak_multiple", ascending=False),
                         hide_index=True, use_container_width=True)
    st.subheader("历史资产池证据")
    if not inventory.empty:
        st.dataframe(inventory, hide_index=True, use_container_width=True)
    snapshots = []
    for stamp in ("20240601", "20241201"):
        frame, meta = data.load_pit_snapshot(stamp)
        if not frame.empty:
            frame["snapshot"] = stamp
            snapshots.append((frame, meta))
    if snapshots:
        choices = [f["snapshot"].iloc[0] for f, _ in snapshots]
        selected = st.selectbox("已计算快照 UTC", choices)
        frame, meta = next(item for item in snapshots if item[0]["snapshot"].iloc[0] == selected)
        st.metric("当时活跃且通过数据完整性筛选的候选数", meta.get("data_candidates", "—"),
                  help="不是已证实可交易资产数")
        st.warning(f"该快照的可交易资格证据数为 {meta.get('tradable_eligible', 0)}；缺少历史交易状态和可执行退出证明。")
        st.dataframe(frame, hide_index=True, use_container_width=True)
    else:
        st.info("暂无历史截面快照。")


def rebound_page():
    heading("EVENT STUDY / SHAKEOUT", "Rebound scanner",
            "从已研究的急跌事件中筛选样本，检查事件形态、匹配对照和后续行情。筛选条件用于探索，不代表已验证阈值。")
    events = cached_events()
    if events.empty:
        st.error("反弹事件数据缺失。请先运行 src/research_rebound_expansion.py。")
        return
    controls = st.columns(5)
    years = sorted(events.year.dropna().astype(int).unique())
    cohorts = sorted(events.cohort.dropna().unique())
    directions = sorted(events.direction.dropna().unique())
    year_pick = controls[0].multiselect("年份", years, default=years)
    cohort_pick = controls[1].multiselect("币池", cohorts, default=cohorts)
    direction_pick = controls[2].multiselect("趋势情景", directions, default=["uptrend_dip"])
    symbols = sorted(events.symbol.dropna().unique())
    symbol_pick = controls[3].selectbox("币种", ["全部", *symbols])
    min_shock = controls[4].number_input("最小冲击 σ", min_value=0.0, max_value=20.0,
                                         value=2.5, step=0.25)
    vol_min, vol_max = st.slider("事件小时成交量倍数", 0.0,
                                 float(max(10, events.volume_multiple.quantile(.99))),
                                 (2.0, float(max(10, events.volume_multiple.quantile(.99)))))
    filter_cols = st.columns(3)
    shock_floor = min(float(events.shock_return.min()), -0.5)
    shock_ceiling = max(float(events.shock_return.max()), 0.5)
    shock_min_pct, shock_max_pct = filter_cols[0].slider(
        "事件小时收益区间", shock_floor * 100, shock_ceiling * 100,
        (shock_floor * 100, shock_ceiling * 100), format="%.1f%%",
        help="事件形成小时的实际收益")
    wick_min, wick_max = filter_cols[1].slider(
        "下影线比例", 0.0, 1.0, (0.0, 1.0), format="%.2f")
    turnover_min = filter_cols[2].number_input(
        "最低小时成交额 USDT", min_value=0.0, max_value=float(events.event_quote_volume.max()),
        value=0.0, step=max(1_000.0, float(events.event_quote_volume.max()) / 1000), format="%.0f")
    subset = events.loc[events.year.isin(year_pick) & events.cohort.isin(cohort_pick) &
                        events.direction.isin(direction_pick) &
                        events.shock_sigma.ge(min_shock) &
                        events.volume_multiple.between(vol_min, vol_max) &
                        events.shock_return.between(shock_min_pct / 100, shock_max_pct / 100) &
                        events.lower_wick_ratio.between(wick_min, wick_max) &
                        events.event_quote_volume.ge(turnover_min)].copy()
    if symbol_pick != "全部":
        subset = subset.loc[subset.symbol.eq(symbol_pick)]
    subset["outcome"] = pd.cut(subset.forward, [-float("inf"), -.03, .03, float("inf")],
                               labels=["继续下跌（<-3%）", "区间（±3%）", "反弹（>3%）"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("符合条件事件", f"{len(subset):,}")
    m2.metric("币种", subset.symbol.nunique())
    m3.metric("24h 收益均值", pct(subset.forward.mean()) if len(subset) else "—")
    m4.metric("匹配超额均值", pct(subset.excess.mean()) if len(subset) else "—")
    left, right = st.columns([1, 1.3])
    with left:
        if len(subset):
            counts = subset.outcome.value_counts().reindex(["反弹（>3%）", "区间（±3%）", "继续下跌（<-3%）"])
            fig = px.bar(x=counts.index, y=counts.values, color=counts.index,
                         title="筛选事件的后续24小时结果", labels={"x": "结果分类", "y": "事件数"},
                         color_discrete_sequence=["#44d6b2", "#8595ab", "#f06d78"])
            fig.update_layout(showlegend=False, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### 事件形态与结果")
        cols = ["event_time", "symbol", "cohort", "year", "direction", "shock_return",
                "shock_sigma", "volume_multiple", "event_quote_volume", "lower_wick_ratio",
                "close_location", "sweep_reclaim", "prior_30d_runup",
                "relative_strength_24h", "forward", "control", "excess", "outcome"]
        st.dataframe(subset.sort_values("event_time", ascending=False)[cols],
                     hide_index=True, use_container_width=True, height=420,
                     column_config={"forward": st.column_config.NumberColumn("24h收益", format="percent"),
                                    "control": st.column_config.NumberColumn("匹配对照", format="percent"),
                                    "excess": st.column_config.NumberColumn("匹配超额", format="percent"),
                                    "event_time": st.column_config.DatetimeColumn("事件 UTC"),
                                    "shock_return": st.column_config.NumberColumn("事件小时收益", format="percent"),
                                    "volume_multiple": st.column_config.NumberColumn("成交量倍数", format="%.2fx"),
                                    "event_quote_volume": st.column_config.NumberColumn("小时成交额USDT", format="localized"),
                                    "lower_wick_ratio": st.column_config.NumberColumn("下影线比例", format="percent"),
                                    "shock_sigma": st.column_config.NumberColumn("冲击 σ", format="%.2f")})
    st.caption("OI 变化和历史爆仓流尚未接入事件表；现有筛选采用价格、成交额及成交量放大。")
    if len(subset):
        labels = subset.apply(lambda r: f"{r.symbol} · {r.event_time:%Y-%m-%d %H:%M} · {r.direction}", axis=1)
        choice = st.selectbox("事件详情", labels.tolist())
        event = subset.loc[labels.eq(choice)].iloc[0]
        st.subheader(f"{event.symbol} · {event.event_time:%Y-%m-%d %H:%M UTC}")
        bars = cached_panel(event.symbol, event.event_time - pd.Timedelta(hours=48),
                            event.event_time + pd.Timedelta(hours=72))
        if not bars.empty:
            if bars.attrs.get("sample_data"):
                st.caption("显示 GitHub 附带的真实行情演示样本（该币该事件周边窗口）；其他事件需本地完整研究面板。未来行情只用于回看。")
            else:
                st.caption("OHLCV 来自本地完整研究面板；未来行情只用于结果回看，不能作为信号输入。")
            fig = go.Figure()
            fig.add_trace(go.Candlestick(x=bars.index, open=bars.open, high=bars.high,
                                         low=bars.low, close=bars.close, name="OHLC"))
            fig.add_vline(x=event.event_time, line_dash="dash", line_color="#f0b95d",
                          annotation_text="事件形成")
            fig.update_layout(title="事件前48小时至后72小时", xaxis_rangeslider_visible=False,
                              template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", height=460)
            st.plotly_chart(fig, use_container_width=True)
            volume_fig = px.area(bars.reset_index(), x="timestamp", y="quote_volume",
                                 title="小时成交额（USDT）", color_discrete_sequence=["#527aa7"])
            volume_fig.add_vline(x=event.event_time, line_dash="dash", line_color="#f0b95d")
            volume_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                     plot_bgcolor="rgba(0,0,0,0)", height=230)
            st.plotly_chart(volume_fig, use_container_width=True)
        else:
            st.warning("事件行情面板未找到对应样本。")
    summary = cached_rebound_summary()
    if not summary.empty:
        with st.expander("全样本年度对照和区间估计"):
            selected = summary.loc[summary.direction.eq("uptrend_dip")]
            st.dataframe(selected, hide_index=True, use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(c, format="percent")
                                         for c in ["mean_forward", "mean_control", "mean_excess",
                                                   "block14_low", "block14_high"]})


def factor_page():
    heading("FACTOR LAB / PREDICTIVE VALIDATION", "Factor research lab",
            "比较已完成的 Rank IC、因子增量检验、形态分组和概率模型迁移。不会在页面中反复搜索最优历史权重。")
    st.subheader("Factor Library · 统一定义")
    catalog = factor_catalog()
    families = sorted(catalog.family.unique())
    chosen_families = st.multiselect("因子类别", families, default=families, key="catalog_families")
    st.dataframe(catalog.loc[catalog.family.isin(chosen_families)], hide_index=True,
                 use_container_width=True)
    st.caption("公式及数据可用时间为研究协议；候选因子尚未获得独立样本外证据。下方历史 IC 属于另一个既有实验，不能直接归给新定义。")
    ic = cached_factor_ic()
    if not ic.empty:
        c1, c2 = st.columns(2)
        factor_options = sorted(ic.factor.unique())
        selected_factors = c1.multiselect("因子", factor_options, default=factor_options)
        horizons = sorted(ic.horizon_hours.unique())
        selected_horizons = c2.multiselect("预测周期（小时）", horizons, default=horizons)
        view = ic.loc[ic.factor.isin(selected_factors) & ic.horizon_hours.isin(selected_horizons)]
        fig = px.bar(view, x="factor", y="mean_rank_ic", color="split", barmode="group",
                     facet_col="horizon_hours", title="横截面 Rank IC：研究分段对照",
                     error_y=(view.ic_ci_high - view.mean_rank_ic).clip(lower=0),
                     error_y_minus=(view.mean_rank_ic - view.ic_ci_low).clip(lower=0),
                     labels={"mean_rank_ic": "平均 Rank IC", "factor": "因子"},
                     color_discrete_map={"development": "#4dd6b4", "validation": "#6e8fba"})
        # Replace asymmetric interval bars with explicitly symmetric bars if only bounds are available.
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", height=470)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(view, hide_index=True, use_container_width=True)
        st.caption("区间来自既有研究脚本；年份与因子覆盖因实验而异。非新鲜留出集。")
    else:
        st.info("尚无因子 IC 结果文件。")

    st.subheader("新增机制候选：价格拒绝、回撤、注意力与成交流确认")
    new_factors = cached_new_factors()
    if not new_factors.empty:
        chosen_factor = st.selectbox("新增候选因子", sorted(new_factors.factor.unique()),
                                     key="new_factor_detail")
        factor_view = new_factors.loc[new_factors.factor.eq(chosen_factor)].copy()
        if factor_view.family.iloc[0] == "risk_forecast_only":
            fig = px.scatter(factor_view, x="split", y="mean_rank_ic",
                             error_y=factor_view.ic_block14_high - factor_view.mean_rank_ic,
                             error_y_minus=factor_view.mean_rank_ic - factor_view.ic_block14_low,
                             title="波动状态与下一日绝对收益的 Rank IC",
                             labels={"split": "研究分段", "mean_rank_ic": "Rank IC"},
                             color_discrete_sequence=["#efb95e"])
            st.plotly_chart(fig, use_container_width=True)
            st.info("这是绝对波动幅度的风险预测信号，不含方向。可研究用于仓位/风险预算，不能直接作为多空 Alpha。")
        else:
            fig = px.bar(factor_view, x="split", y="mean_rank_ic",
                         error_y=factor_view.ic_block14_high - factor_view.mean_rank_ic,
                         error_y_minus=factor_view.mean_rank_ic - factor_view.ic_block14_low,
                         color="split", title="新增方向因子：24小时收益 Rank IC",
                         labels={"split": "研究分段", "mean_rank_ic": "Rank IC"},
                         color_discrete_map={"development": "#4dd6b4", "validation": "#6e8fba"})
            fig.add_hline(y=0, line_color="#8392a6")
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(factor_view, hide_index=True, use_container_width=True)
        st.caption("统一按滚动成交额筛选前15个币，每日调仓、25%仓位调整；费用为单边10/30bps。资金费率、借币和市场冲击未计入。历史验证段已反复查看。")
        with st.expander("本轮所有候选对比"):
            st.dataframe(new_factors, hide_index=True, use_container_width=True)

    st.subheader("反弹形态的跨年诊断")
    patterns = cached_patterns()
    if not patterns.empty:
        names = sorted(patterns.pattern.unique())
        chosen = st.selectbox("形态", names)
        view = patterns.loc[patterns.pattern.eq(chosen)]
        fig = px.scatter(view, x="year", y="mean_excess", color="cohort", size="events",
                         symbol="condition", hover_data=["events", "symbols", "block14_low", "block14_high"],
                         title="形态条件与匹配超额：跨年度", labels={"mean_excess": "匹配超额", "year": "年份"})
        fig.add_hline(y=0, line_color="#75869d")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(view, hide_index=True, use_container_width=True)

    probability = cached_probability()
    if not probability.empty:
        st.subheader("反弹概率模型迁移检查")
        auc_fig = px.line(probability, x="year", y="auc", color="cohort", markers=True,
                          title="排序能力 · AUC（越高越好）")
        auc_fig.add_hline(y=0.5, line_dash="dot", line_color="#8796a9")
        auc_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)")
        brier_rows = probability.melt(id_vars=["cohort", "year"],
                                      value_vars=["brier", "baseline_brier"],
                                      var_name="model", value_name="score")
        brier_fig = px.line(brier_rows, x="year", y="score", color="model", line_dash="cohort",
                            markers=True, title="概率误差 · Brier（越低越好）")
        brier_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)")
        ml_left, ml_right = st.columns(2)
        ml_left.plotly_chart(auc_fig, use_container_width=True)
        ml_right.plotly_chart(brier_fig, use_container_width=True)
        st.dataframe(probability, hide_index=True, use_container_width=True)
        st.warning("模型是回顾性诊断；后续年份表现弱于简单基准，不构成交易模型。")
    decisions = data.load_factor_decisions()
    if not decisions.empty:
        with st.expander("已登记因子结论"):
            st.dataframe(decisions, hide_index=True, use_container_width=True)


def extreme_altcoin_page():
    heading("EXTREME ALTCOIN / TAIL PATHS", "Extreme altcoin lab",
            "比较高涨幅合约路径与同一筛选总体中的其他币种。当前数据始于合约上市，不能研究 DEX 初始发行或链上持仓。")
    cases = data.load_altcoin_paths()
    screen = data.load_2024_screen()
    if not screen.empty:
        screen = screen.sort_values("max_trough_to_peak_multiple", ascending=False).copy()
        threshold = st.slider("高涨幅组门槛（上市后谷底至峰值）", 2.0, 30.0, 10.0, 1.0)
        screen["group"] = screen.max_trough_to_peak_multiple.ge(threshold).map(
            {True: f"≥{threshold:.0f}x", False: f"<{threshold:.0f}x"})
        k1, k2, k3 = st.columns(3)
        k1.metric("2024合格合约数", f"{len(screen):,}")
        k2.metric("高涨幅合约", f"{screen.max_trough_to_peak_multiple.ge(threshold).sum():,}")
        k3.metric("100x 合约", f"{screen.max_trough_to_peak_multiple.ge(100).sum():,}")
        fig = px.scatter(screen, x="quote_volume_on_trough_day", y="max_trough_to_peak_multiple",
                         color="group", hover_name="symbol", log_x=True,
                         title="2024年宽口径合约：流动性与事后涨幅",
                         labels={"quote_volume_on_trough_day": "谷底日成交额（USDT，对数轴）",
                                 "max_trough_to_peak_multiple": "上市后谷底至峰值倍数"},
                         color_discrete_sequence=["#45d6b0", "#7590af"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        group_stats = screen.groupby("group", as_index=False).agg(
            contracts=("symbol", "size"), median_multiple=("max_trough_to_peak_multiple", "median"),
            median_trough_turnover=("quote_volume_on_trough_day", "median"),
            median_peak_turnover=("quote_volume_on_peak_day", "median"),
            median_sustained_days=("sustained_days", "median"))
        st.subheader("高涨幅组与其余合约")
        st.dataframe(group_stats, hide_index=True, use_container_width=True)
        st.dataframe(screen, hide_index=True, use_container_width=True)
        st.caption("该 2024 总体经过活跃天数和成交额筛选，仍有存活者偏差；高涨幅使用事后最低价，不可直接交易。")
    if not cases.empty:
        st.subheader("2024–2026 回顾性扩展案例")
        st.dataframe(cases.sort_values("max_trough_to_peak_multiple", ascending=False),
                     hide_index=True, use_container_width=True)
    st.info("失败 DEX token、发行地址、初始流通、LP 变化、持仓集中度及可执行卖出深度尚未接入。当前不能做可信的 DEX 百倍币赢家/失败者匹配。")


def ml_page():
    heading("MODEL RESEARCH / GENERALIZATION", "ML research",
            "呈现已有概率模型的样本外迁移诊断。模型训练和超参数搜索不在网页内运行，避免把交互筛选变成反复拟合历史。")
    probability = cached_probability()
    if probability.empty:
        st.info("尚无可显示的概率模型结果。")
        return
    fixed = probability.loc[probability.cohort.eq("fixed50")].copy()
    ml_left, ml_right = st.columns(2)
    auc_fig = px.line(fixed, x="year", y="auc", markers=True,
                      title="排序能力 · AUC（越高越好）",
                      color_discrete_sequence=["#48d6b2"])
    auc_fig.add_hline(y=0.5, line_dash="dot", line_color="#8796a9", annotation_text="随机参考")
    auc_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
    brier_rows = fixed.melt(id_vars=["year"], value_vars=["brier", "baseline_brier"],
                            var_name="model", value_name="score")
    brier_fig = px.line(brier_rows, x="year", y="score", color="model", markers=True,
                        title="概率误差 · Brier（越低越好）",
                        color_discrete_map={"brier": "#ed7b82", "baseline_brier": "#7590af"})
    brier_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)")
    ml_left.plotly_chart(auc_fig, use_container_width=True)
    ml_right.plotly_chart(brier_fig, use_container_width=True)
    st.dataframe(probability, hide_index=True, use_container_width=True)
    st.markdown("""
**当前结论：拒绝作为策略信号。** 2024 固定币池是训练集，后续固定币池的 AUC 与校准误差变差；
额外 26 币池也非随机外部样本。概率输出未经过独立前瞻校准。

**暂未运行 LightGBM / XGBoost / HMM。** 当前标签规模和时间稳定性不足以支持更复杂模型的收益主张；
先要求简单模型在真正前瞻样本中稳定优于常数与透明因子基准。
""")


def strategy_risk_page():
    heading("STRATEGY LAB / PORTFOLIO RISK", "Strategy & risk analytics",
            "汇总已有策略对照、执行成本和容量证据。研究结果按各自口径呈现，不把事件超额误标为可交易组合收益。")
    funding_months = data.load_strategy_artifact("funding_holdout2026_months.csv")
    capacity = data.load_strategy_artifact("funding_capacity_summary.csv")
    replay = data.load_strategy_artifact("hourly_capacity_results.csv")
    hedged = data.load_strategy_artifact("hedged_carry.csv")
    rebounds = cached_rebound_summary()
    left, right = st.columns(2)
    with left:
        st.subheader("研究基准：资金费率组合月度结果")
        if not funding_months.empty:
            costs = sorted(funding_months.cost_bps.dropna().unique())
            cost = st.selectbox("单边费用假设（bps）", costs, index=0)
            view = funding_months.loc[funding_months.cost_bps.eq(cost)].copy()
            view["equity"] = (1 + view.total_return).cumprod()
            fig = px.bar(view, x="month", y="total_return", color="total_return",
                         color_continuous_scale=["#ed7b82", "#26374b", "#48d6b2"],
                         title=f"2026冻结测试月度收益 · {cost:g} bps",
                         labels={"month": "月份", "total_return": "月度收益"})
            fig.add_hline(y=0, line_color="#8292a7")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(view, hide_index=True, use_container_width=True,
                         column_config={"total_return": st.column_config.NumberColumn("收益", format="percent"),
                                        "max_drawdown": st.column_config.NumberColumn("回撤", format="percent")})
            st.caption("项目既有冻结资金费率基准结果；完整统计验收未通过，且 2026 有数据缺口的临时性说明见 README。")
        else:
            st.info("资金费率月度结果文件未找到。")
    with right:
        st.subheader("容量与执行压力")
        if not capacity.empty:
            st.dataframe(capacity, hide_index=True, use_container_width=True)
        if not replay.empty:
            view = replay.loc[replay.scenario.astype(str).str.contains("cap1pct", na=False)]
            st.dataframe(view, hide_index=True, use_container_width=True)
            st.caption("参与率限额下仍存在延迟、未成交和残余仓位风险；撮合为小时级代理。")
    if not hedged.empty:
        with st.expander("其他已研究组合对照（非主要策略）"):
            st.dataframe(hedged, hide_index=True, use_container_width=True)
    if not rebounds.empty:
        st.subheader("反弹研究：事件超额，不等同组合收益")
        st.dataframe(rebounds, hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(c, format="percent") for c in
                                    ["mean_forward", "mean_control", "mean_excess", "block14_low", "block14_high"]})
    st.warning("现有策略研究数据口径不同，页面不计算未经统一成交模型重跑的多策略组合 Sharpe 或组合收益。")


def registry_page():
    heading("RESEARCH REGISTRY / REPRODUCIBILITY", "Research registry",
            "查看既有结论，并将新假设、数据版本摘要和研究结论保存为本地 JSON 实验记录。")
    experiments = list_experiments()
    if experiments:
        st.dataframe(pd.DataFrame(experiments), hide_index=True, use_container_width=True)
    else:
        st.caption("还没有通过界面创建的记录；下面先展示项目已有的研究结果索引。")
    st.subheader("已有研究结果")
    studies = pd.DataFrame([
        {"研究": "急跌反弹跨年匹配研究", "状态": "exploratory / not validated",
         "结论": "2024 正、2025/2026 转负；规则未通过稳定性检验",
         "文件": "docs/ALTCOIN_REBOUND_STUDY.md"},
        {"研究": "七特征反弹概率迁移", "状态": "rejected",
         "结论": "2025–2026 排序与概率校准弱于常数基准",
         "文件": "docs/REBOUND_PROBABILITY_TRANSFER.md"},
        {"研究": "因子横截面 Rank IC", "状态": "exploratory",
         "结论": "区间和分段比较；未构成新的未触碰留出验证",
         "文件": "docs/results/horizon_ic.csv"},
        {"研究": "2024–2026 极端山寨币路径", "状态": "retrospective case study",
         "结论": "期货上市后无百倍样本；不能代表 DEX 上市前表现",
         "文件": "docs/ALTCOIN_REBOUND_STUDY.md"},
        {"研究": "因子筛选决策记录", "状态": "mixed / mostly failed gates",
         "结论": "保留失败候选与验证门槛，不自动批准策略",
         "文件": "docs/results/factor_decisions.csv"},
    ])
    st.dataframe(studies, hide_index=True, use_container_width=True)

    artifacts = data.result_inventory()
    available = artifacts.loc[artifacts.available, "file"].tolist()
    docs = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").glob("*.md"))
    if available:
        default_data = "docs/results/rebound_expansion_summary.csv"
        choices = [f"docs/results/{name}" for name in available]
        if default_data not in choices:
            default_data = choices[0]
    else:
        default_data = docs[0] if docs else "README.md"
        choices = docs or ["README.md"]
    with st.form("experiment_record", clear_on_submit=True):
        st.subheader("记录一次研究")
        title = st.text_input("实验名称")
        hypothesis = st.text_area("假设与因子定义")
        c1, c2 = st.columns(2)
        family = c1.selectbox("研究方向", ["rebound", "momentum", "order_flow",
                                             "carry_benchmark", "extreme_altcoin", "portfolio", "other"])
        status = c2.selectbox("实验状态", ["exploratory", "confirmatory", "rejected", "prospective"])
        dataset_file = st.selectbox("关联数据或结果文件", choices,
                                    index=choices.index(default_data) if default_data in choices else 0)
        metrics = st.text_area("指标和结果摘要", placeholder="样本量、IC、净收益、风险或区间估计")
        conclusion = st.text_area("结论及限制")
        submitted = st.form_submit_button("保存实验记录", type="primary")
    if submitted:
        try:
            saved = record_experiment(title=title, hypothesis=hypothesis, family=family,
                                      status=status, dataset=dataset_file, metrics=metrics,
                                      conclusion=conclusion)
            st.success(f"实验记录已保存：{saved.relative_to(ROOT).as_posix()}")
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    st.caption("记录包含创建时间、Git 提交号（如可读取）、所选文件 SHA-256、实验状态和结论。新记录保存在 artifacts/experiments/，不会自动上传。")


def recovery_page():
    st.title("急跌后的反转与风险")
    lab = ROOT / "docs/RECOVERY_LAB.html"
    if not lab.exists():
        st.info("研究页尚未生成。请检查 docs/RECOVERY_RESEARCH.md 中的复现步骤。")
        return
    st.download_button("下载独立离线版", data=lab.read_bytes(), file_name=lab.name, mime="text/html")
    st.components.v1.html(lab.read_text(encoding="utf-8"), height=1250, scrolling=True)


PAGES = {
    "Overview": ("研究总览", overview_page),
    "Market Explorer": ("市场与币种探索", market_page),
    "Rebound Scanner": ("反弹事件扫描", rebound_page),
    "Recovery Lab": ("反转与下行风险", recovery_page),
    "Factor Lab": ("因子研究", factor_page),
    "Extreme Altcoin Lab": ("极端山寨币", extreme_altcoin_page),
    "ML Research": ("模型迁移诊断", ml_page),
    "Strategy & Risk": ("策略与风险", strategy_risk_page),
    "Research Registry": ("研究实验记录", registry_page),
}

with st.sidebar:
    st.markdown("<div class='eyebrow'>CRYMON · QUANT RESEARCH</div>", unsafe_allow_html=True)
    st.markdown("## Research Terminal")
    st.caption("Local · Historical · Auditable")
    page_name = st.radio("研究模块", list(PAGES), format_func=lambda key: PAGES[key][0])
    st.divider()
    st.markdown("**研究环境**")
    st.markdown('<span class="status-pill">RESEARCH ONLY</span>', unsafe_allow_html=True)
    st.caption("历史归档数据 · 非实时行情 · 无真实下单")
    if st.button("刷新本地数据缓存", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

PAGES[page_name][1]()

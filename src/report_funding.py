"""Generate auditable funding findings, plots and a portable source bundle."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    plt.switch_backend("Agg")
    out = ROOT / "outputs"
    def heldout_file(suffix):
        original = out / f"funding_holdout2026{suffix}"
        return original if original.exists() else out / f"funding_holdout2026_provisional{suffix}"
    study = pd.read_csv(out / "derivatives_search.csv")
    stress = pd.read_csv(out / "funding_stress.csv")
    holdout = pd.read_csv(heldout_file(".csv"))
    record = json.loads(heldout_file("_record.json").read_text())
    old_curves = pd.read_csv(out / "derivatives_curves.csv.gz", parse_dates=["timestamp"])
    new_curves = pd.read_csv(heldout_file("_curves.csv.gz"), parse_dates=["timestamp"])
    gap_crosscheck = pd.read_csv(out / "funding_gap_crosscheck.csv")
    source_unverified = len(gap_crosscheck) > 0
    hourly_summary = pd.read_csv(out / "hourly_capacity_results.csv")
    carry = pd.read_csv(out / "hedged_carry.csv")
    turnover_stress = pd.read_csv(out / "hedged_turnover.csv")
    execution_audit = pd.read_csv(out / "funding_execution_audit.csv")
    capacity = pd.read_csv(out / "funding_capacity_audit.csv")
    selected_capacity = capacity.loc[(capacity.scenario == "original") & (capacity.split == "2026")]
    capacity_summary = selected_capacity.groupby("initial_capital_usdt").agg(
        max_participation=("max_prior_hour_participation", "max"),
        total_trades=("trades", "sum"), above1pct=("trades_above_1pct", "sum"),
        above5pct=("trades_above_5pct", "sum"))
    capacity_summary["fraction_above1pct"] = capacity_summary.above1pct / capacity_summary.total_trades
    capacity_summary["fraction_above5pct"] = capacity_summary.above5pct / capacity_summary.total_trades
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for label, frame in [
        ("Development 2023-2024H1", old_curves.loc[(old_curves.factor == "carry_7d") & (old_curves.split == "development")]),
        ("Validation 2024H2", old_curves.loc[(old_curves.factor == "carry_7d") & (old_curves.split == "validation")]),
        ("Frozen test 2026", new_curves.loc[new_curves.cost_bps == 10]),
    ]:
        axes[0, 0].plot(range(len(frame)), (1 + frame.net).cumprod().to_numpy(), label=label)
    axes[0, 0].set_title("7-day funding rank: net equity, each period starts at 1")
    axes[0, 0].set_xlabel("Trading days within period")
    axes[0, 0].legend(fontsize=8)
    for cost in [10, 30]:
        frame = new_curves.loc[new_curves.cost_bps == cost]
        equity = (1 + frame.net).cumprod()
        peak = equity.cummax().clip(lower=1)
        axes[0, 1].plot(frame.timestamp, equity / peak - 1, label=f"{cost} bps")
    axes[0, 1].set_title("2026 test drawdown")
    axes[0, 1].legend()
    months = pd.read_csv(heldout_file("_months.csv"))
    months = months.loc[months.cost_bps == 10]
    axes[1, 0].bar(months.month, months.total_return * 100,
                   color=["#15847c" if x >= 0 else "#cf665b" for x in months.total_return])
    axes[1, 0].set_title("2026 test monthly net returns (%)")
    axes[1, 0].tick_params(axis="x", rotation=45)
    component = holdout.set_index("cost_bps")[["price_sum", "funding_sum", "cost_sum"]].copy()
    component.cost_sum *= -1
    component.plot.bar(ax=axes[1, 1], color=["#476aac", "#15847c", "#cf665b"])
    axes[1, 1].set_title("2026 arithmetic P&L contributions (not compounded)")
    axes[1, 1].set_xlabel("One-way cost (bps)")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
        if ax is not axes[0, 0]:
            ax.axhline(0, color="#555", linewidth=0.6)
    axes[0, 0].axhline(1, color="#555", linewidth=0.6, linestyle="--")
    title = "Funding rank: 2026 source gaps unresolved; results PROVISIONAL" if source_unverified else "Funding-factor test: acceptance NOT passed"
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(out / "funding_research.png", dpi=150)
    plt.close(fig)
    replay_fig, replay_axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for row in hourly_summary.loc[hourly_summary.split == "2026"].itertuples():
        ledger = pd.read_csv(out / f"hourly_replay_2026_{row.scenario}.csv.gz", parse_dates=["timestamp"])
        label = f"{row.scenario}" + (" (residual open)" if not row.terminal_closed else "")
        replay_axes[0].plot(ledger.timestamp, ledger.equity / row.initial_capital_usdt, label=label)
        replay_axes[1].plot(ledger.timestamp, ledger.net * 100, label=label, linewidth=0.8)
    replay_axes[0].set_ylabel("NAV / initial capital")
    replay_axes[0].legend(fontsize=8)
    replay_axes[1].set_ylabel("Actual net exposure (%)")
    for ax in replay_axes:
        ax.grid(alpha=0.2)
    replay_fig.suptitle("Hourly paper execution: 1% volume cap; 2026 funding data PROVISIONAL")
    replay_fig.tight_layout()
    replay_fig.savefig(out / "hourly_execution.png", dpi=150)
    plt.close(replay_fig)
    report = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>资金费率因子研究</title>
<style>body{font:16px/1.85 system-ui;max-width:1250px;margin:40px auto;padding:24px;color:#234}h1,h2{line-height:1.4}table{border-collapse:collapse;font-size:13px}th,td{padding:8px;border-bottom:1px solid #ccc;text-align:right}img{width:100%}.note{padding:16px;background:#edf3f7}</style>
<h1>资金费率因子：冻结规则后的新时间检验</h1>
<p class="note">2026结果已降级为暂定诊断：AXS、ENJ、KAVA、ZIL、ZRX在2026-06-24有5个未核实资金结算间隔缺口，官方API请求超时，日档未补齐。不能确认是漏档还是未结算；没有虚构缺失费率。原7日资金费率候选也未通过完整统计验收。默认评估现在会拒绝这类数据；显式provisional选项只能复现诊断，不能形成验证结论。</p>
<h2>定义与执行</h2><p>每小时读取最近一次已结算资金费率，除以当次结算间隔小时数；最后168个小时取平均再取负号。合约按过去7天成交金额选前40，信号形成于UTC第00小时收盘，01点开盘执行，持有至下一日01点。横截面得分排名去均值，总敞口上限100%、目标净敞口零，每日向目标调整25%。仓位漂移由价格计算，资金支付改变净值，不改变持有合约数量。每笔交易单边10或30基点，包含期末平仓。</p>
<h2>开发、验证、新时间样本</h2>'''
    report += study.loc[study.factor == "carry_7d"].to_html(index=False, float_format=lambda x: f"{x:.5f}")
    report += holdout.to_html(index=False, float_format=lambda x: f"{x:.5f}")
    report += f'<p>新检验333个交易日；正式信号区间2026-01-01至2026-11-29，2025-12仅预热。协议SHA-256：<code>{record["protocol_sha256"]}</code>。验收结果：{record["acceptance_passed"]}。10基点下净收益需为正、NW t&gt;1.96、14日块自助法均值区间下限&gt;0，同时30基点净收益为正。后两项统计门槛未通过；该时间样本现在已消耗。</p>'
    report += '<img src="funding_research.png" alt="资金费率研究图"><h2>旧验证样本的诊断</h2>'
    report += stress.to_html(index=False, float_format=lambda x: f"{x:.5f}")
    report += '<p>剔除HBAR/CRV/MANA是事后贡献诊断，不能作为新策略。流动性与波动率控制只用当时横截面信息。价差反转因子在验证中失败，完整候选表保留在derivatives_search.csv。</p><h2>现货多头—永续空头对照</h2>'
    report += carry.to_html(index=False, float_format=lambda x: f"{x:.5f}")
    report += '<h2>无交易区间与资金预留检验</h2><p>partial为原始25%部分调仓、目标总敞口100%；partial75将目标总敞口降至75%，用于隔离敞口变化影响；buffered同样目标75%、硬上限100%，仓位数量偏离目标不超过25%时不调整。三者都收取实际两腿调仓和平仓成本。该检验只用旧开发和验证数据。</p>'
    report += turnover_stress.to_html(index=False, float_format=lambda x: f"{x:.5f}")
    report += '<h2>执行时点、标记价与单币风险审查</h2><p>以下是已消耗样本上的事后诊断，不改变原冻结策略，也不是新的样本外成绩。延迟场景将入场和退出同步后移，始终持有24小时；资金支付窗口随之移动。worst_hourly_mark在每个结算事件对应的小时高低标记价内，选择最不利于实际多空持仓的一端。max5pct_weight只在调仓时点约束单币绝对权重，不能保证盘中不超限。</p>'
    report += execution_audit.to_html(index=False, float_format=lambda x: f"{x:.5f}")
    report += '<h2>容量警示：固定手续费不足以证明可执行</h2><p>以下以原策略2026年的调仓单为例，将随净值变化的真实估算交易金额除以决策时已观测完整的一小时成交金额。1%与5%为诊断阈值，不代表交易所实际限额，也未执行限量。表中不含期末清仓参与率。max_participation=1.0表示订单金额等于此前一小时总成交金额。</p>'
    report += capacity_summary.to_html(float_format=lambda x: f"{x:.5f}")
    report += '<p>100万美元规模存在显著的成交参与率问题。因此上述16.29%不能直接当作该规模的可交易净收益；需要逐小时限量成交、延迟订单及真实价差/冲击模型。当前容量审查不调整原策略或重选因子。</p>'
    report += '<h2>逐小时限量成交与剩余订单</h2><p>订单按前一小时已知成交金额限量提交，再以当小时实际成交金额的1%限制模拟成交；用该小时VWAP作为价格代理，全部记在小时末。该小时资金支付使用成交前持仓。这是明确的小时近似，不是订单簿成交证明。订单每小时续挂、每天按新目标替换，清仓也受限。不能完成清仓时保留持仓及按市价估值，不能将这类收益视为全部兑现。总敞口和净敞口是目标，未成交会产生实际偏离。</p>'
    report += hourly_summary.to_html(index=False, float_format=lambda x: f"{x:.5f}")
    report += '<img src="hourly_execution.png" alt="逐小时执行与敞口"><h2>资金记录缺口交叉核对</h2>'
    report += gap_crosscheck[["symbol", "gap_end", "gap_hours", "declared_hours", "status"]].to_html(index=False)
    report += '''<p>两腿持有完全相等的基础币数量，总名义敞口上限100%，约半数资本购买现货，其余作为现金/合约抵押。正资金费率策略的高日频夏普伴随很低的绝对收益；不能用高夏普隐去手续费、抵押资金机会成本和交易所风险。</p>
<h2>数据与限制</h2><p>开发/验证共有3594个月度衍生品档案，新时间样本1800份，全部核验官方SHA-256及ZIP CRC。发现2023-02-24标记价月档缺口，另从官方日档补齐49个币种；新时间样本另有50份日档补丁。日档仅补缺失时点，不覆盖月档已有价格。修复记录可复核。</p>
<p>已知资金支付按实际毫秒事件归属持有窗口，但结算标记价用该小时开盘标记价近似；未核实记录使2026流水不完整。小时模型施加成交量限制，但尚未模拟保证金、盘中强平、订单簿价差、非线性冲击或交易所最小数量规则；50币名单固定，仍有选择偏差。净收益以现金基准、现金利息为零计算；不能把正累计收益理解为持续稳定。</p>
<p>官方来源：<a href="https://github.com/binance/binance-public-data">Binance公开数据</a>；<a href="https://www.binance.com/en-NZ/support/faq/detail/360033525031">资金费率与资金支付说明</a>。候选公式和回测为本项目实现。</p></html>'''
    (out / "funding_research_report.html").write_text(report, encoding="utf-8")
    # Source-only package plus compact result snapshots; never bundle raw archives,
    # local tool installs, .git, credentials or generated position panels.
    snapshots = ["derivatives_search.csv", "funding_stress.csv", "hedged_carry.csv", "hedged_turnover.csv",
                 "funding_holdout2026.csv", "funding_holdout2026_months.csv",
                 "funding_holdout2026_record.json", "funding_research_report.html", "funding_research.png",
                 "funding_execution_audit.csv", "funding_execution_protocol.json"]
    snapshots.extend(["hourly_capacity_results.csv", "hourly_capacity_protocol.json", "hourly_execution.png",
                      "funding_gap_crosscheck.csv", "funding_holdout2026_provisional_record.json",
                      "funding_source_status.json"])
    # Completed pilot snapshots only; a still-writing full-download manifest
    # must not be packaged as completed evidence.
    for pilot_name in ["metrics_pilot.csv", "metrics_pilot_files.csv", "metrics_pilot_coverage.csv"]:
        if (out / pilot_name).exists():
            snapshots.append(pilot_name)
    # Full-study evidence is bundled only after the completed report exists.
    if (out / "open_interest_report.html").exists():
        snapshots.extend(["open_interest_search.csv", "open_interest_protocol.json",
            "open_interest_incremental.csv", "open_interest_incremental_protocol.json",
            "open_interest_months.csv", "metrics_full_coverage.csv",
            "metrics_downloads_snapshot.csv.gz", "open_interest_report.html",
            "open_interest_research.png", "oi_hourly_results.csv", "oi_hourly_protocol.json",
            "oi_daily_cost_stress.csv", "oi_attribution.csv", "oi_hourly_source_audit.csv"])
        snapshots.extend(["oi_risk_stress.csv", "oi_risk_protocol.json"])
        snapshots.extend(["account_components.csv", "account_components_protocol.json",
            "account_components_rank_similarity.csv", "account_components_attribution.csv",
            "account_components.png"])
    for completed_study, evidence in [
        ("positioning_divergence_protocol.json", ["positioning_divergence.csv",
            "positioning_divergence_incremental.csv", "positioning_divergence_attribution.csv"]),
        ("funding_shock_protocol.json", ["funding_shock.csv", "funding_shock_incremental.csv"]),
        ("leverage_fragility_protocol.json", ["leverage_fragility.csv",
            "leverage_fragility_incremental.csv"]),
        ("funding_persistence_protocol.json", ["funding_persistence.csv",
            "funding_persistence_incremental.csv"]),
        ("historical_prices_content_protocol.json", ["historical_universe_inventory.csv",
            "historical_universe_protocol.json", "historical_prices_protocol.json",
            "historical_prices_symbols.csv", "historical_prices_months.csv",
            "historical_universe_report.html", "historical_universe_coverage.png"]),
    ]:
        protocol_path = out / completed_study
        if protocol_path.exists() and json.loads(protocol_path.read_text())["status"] == "completed":
            snapshots.extend([completed_study, *evidence])
    if (out / "factor_decisions_protocol.json").exists():
        snapshots.extend(["factor_decisions.csv", "factor_decisions_protocol.json"])
    if (out / "taker_field_pilot_protocol.json").exists():
        snapshots.extend(["taker_field_pilot.csv", "taker_field_pilot_protocol.json"])
    oi_flow_protocol = out / "oi_aggressive_flow_protocol.json"
    if oi_flow_protocol.exists() and json.loads(oi_flow_protocol.read_text())["status"] == "completed":
        snapshots.extend(["oi_aggressive_flow.csv", "oi_aggressive_flow_incremental.csv",
                          "oi_aggressive_flow_protocol.json"])
    horizon_protocol = out / "horizon_ic_protocol.json"
    if horizon_protocol.exists() and json.loads(horizon_protocol.read_text())["status"] == "completed":
        snapshots.extend(["horizon_ic.csv", "horizon_ic_protocol.json"])
    mechanism_protocol = out / "carry_mechanism_protocol.json"
    if mechanism_protocol.exists() and json.loads(mechanism_protocol.read_text())["status"] == "completed":
        snapshots.extend(["carry_mechanism.csv", "carry_mechanism_months.csv",
                          "carry_mechanism_protocol.json"])
    capacity_summary.to_csv(out / "funding_capacity_summary.csv")
    snapshots.append("funding_capacity_summary.csv")
    snapshot_dir = ROOT / "docs/results"
    snapshot_dir.mkdir(exist_ok=True)
    for name in snapshots:
        source = out / name
        if not source.exists() and name.startswith("funding_holdout2026") and "provisional" not in name:
            source = heldout_file(name.removeprefix("funding_holdout2026"))
        shutil.copyfile(source, snapshot_dir / name)
    names = ["README.md", "LICENSE", "CONTRIBUTING.md", "pyproject.toml", "requirements.txt", ".gitignore"]
    for folder in ["src", "tests", "config", "docs", ".github"]:
        names.extend(str(p.relative_to(ROOT)) for p in (ROOT / folder).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts)
    with zipfile.ZipFile(out / "crypto_alpha_github_ready.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(set(names)):
            archive.write(ROOT / name, Path("crypto-alpha") / name)
    print("Saved funding report, chart and GitHub source bundle", flush=True)


if __name__ == "__main__":
    main()

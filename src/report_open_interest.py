"""Publish the complete finite OI screen, including negative findings."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from research_derivatives import ROOT


def main():
    plt.switch_backend("Agg")
    out = ROOT / "outputs"
    screen = pd.read_csv(out / "open_interest_search.csv")
    incremental = pd.read_csv(out / "open_interest_incremental.csv")
    curves = pd.read_csv(out / "open_interest_curves.csv.gz", parse_dates=["timestamp"])
    protocol = json.loads((out / "open_interest_protocol.json").read_text())
    replay_protocol = json.loads((out / "oi_hourly_protocol.json").read_text())
    replay = pd.read_csv(out / "oi_hourly_results.csv")
    risk_protocol = json.loads((out / "oi_risk_protocol.json").read_text())
    risk = pd.read_csv(out / "oi_risk_stress.csv")
    components = pd.read_csv(out / "account_components.csv")
    component_protocol = json.loads((out / "account_components_protocol.json").read_text())
    if len(screen) != 28 or len(replay) != 8 or replay_protocol["status"] != "completed post-selection diagnostics; no new holdout":
        raise ValueError("Incomplete OI study outputs")
    if replay_protocol["source_fingerprint"] != protocol["source_fingerprint"]:
        raise ValueError("Mismatched source versions")
    if len(risk) != 28 or risk_protocol["status"] != "completed post-selection diagnostics; no new holdout" or risk_protocol["source_fingerprint"] != protocol["source_fingerprint"]:
        raise ValueError("Incomplete or mismatched risk diagnostics")
    if len(components) != 16 or component_protocol["status"] != "completed post-screen diagnostics; no new holdout" or component_protocol["source_fingerprint"] != protocol["source_fingerprint"]:
        raise ValueError("Incomplete or mismatched account decomposition")
    coverage = pd.read_csv(out / "metrics_full_coverage.csv")
    audit = pd.read_csv(out / "metrics_full_files.csv")
    manifest = pd.read_csv(out / "metrics_downloads.csv")
    manifest.to_csv(out / "metrics_downloads_snapshot.csv.gz", index=False,
                    compression={"method": "gzip", "mtime": 0})
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for row, split in enumerate(["development", "validation"]):
        for col, delay in enumerate([10, 60]):
            ax = axes[row, col]
            subset = curves.loc[(curves.split == split) & (curves.delay_minutes == delay)]
            for name, group in subset.groupby("factor", sort=False):
                ax.plot(group.timestamp, (1 + group.net).cumprod(), label=name,
                        linewidth=2 if name in ["carry_control", "accounts_crowding_contra"] else 1)
            ax.set_title(f"{split}; assumed delay {delay}min")
            ax.axhline(1, color="gray", linewidth=0.6)
            ax.grid(alpha=0.2)
            ax.tick_params(axis="x", rotation=20)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Fixed7-candidate screen: REUSED2023-2024; daily theoretical fills;10bps")
    fig.tight_layout()
    fig.savefig(out / "open_interest_research.png", dpi=150)
    plt.close(fig)
    component_curves = pd.read_csv(out / "account_components_curves.csv.gz", parse_dates=["timestamp"])
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for row, split in enumerate(["development", "validation"]):
        for col, fee in enumerate([10, 30]):
            ax = axes[row, col]
            subset = component_curves.loc[(component_curves.split == split) & (component_curves.fee_bps == fee)]
            for name, group in subset.groupby("factor", sort=False):
                ax.plot(group.timestamp, (1 + group.net).cumprod(), label=name)
            ax.set_title(f"{split}; {fee}bps one way; matched coverage")
            ax.axhline(1, color="gray", linewidth=0.6)
            ax.grid(alpha=0.2)
            ax.tick_params(axis="x", rotation=20)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Account crowding decomposition: unstable across REUSED periods; no new holdout")
    fig.tight_layout()
    fig.savefig(out / "account_components.png", dpi=150)
    plt.close(fig)
    def table(frame):
        return frame.to_html(index=False, float_format=lambda x: f"{x:.6f}")
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>持仓量与账户拥挤：完整筛选与增量验证</title>
<style>body{font:16px/1.8 system-ui;max-width:1450px;margin:35px auto;padding:20px;color:#234}table{border-collapse:collapse;font-size:12px}td,th{padding:7px;border:1px solid #ddd;text-align:right}.scroll{overflow:auto}img{width:100%}.note{padding:18px;background:#fff2d6}code{overflow-wrap:anywhere}</style>
<h1>持仓量与账户拥挤因子研究</h1>
<p class="note">这一轮没有找到已被证明有效的新因子。账户拥挤反向值得保留为研究候选，但证据仍弱：统计区间跨零，收益集中，移除开发期贡献最大的RUNE、BCH、SOL后，开发期净收益从16.09%变为−1.48%。全部使用已反复研究的2023–2024样本；没有新的样本外成绩，未读取2026持仓数据。</p>
<h2>数据与固定规则</h2><p>50个固定USDT币种，按过去7天合约成交金额取前40。预先写下7个候选（含资金费率对照），不按结果翻转符号；10与60分钟为假定可用延迟，之后最多容忍20分钟陈旧。所有候选共享五字段和因子的完整观测条件，少于10个可用币种不交易。每日向目标调整25%，目标总敞口1、净敞口0，支付实际观测资金费，每成交金额单边10基点并计期末平仓。</p>'''
    html += f'<p>共{len(manifest):,}个请求，{int((manifest.status == "verified").sum()):,}份档案核验通过，{int((manifest.status == "unavailable").sum())}份不可用；未填造缺档。读取{int(audit.rows.sum()):,}行源记录，文件内重复标签{int(audit.duplicate_labels.sum())}条；冲突标签检查为硬失败。覆盖率不代表可预测性。</p>'
    html += table(coverage.groupby("assumed_delay_minutes", as_index=False)[["positive_oi_hour_fraction", "all_fields_hour_fraction"]].mean())
    html += '<h2>完整结果</h2><p>return为累计净收益，非年化；rank_ic仅衡量价格收益，不含资金支付，也没有反映部分调仓后持仓。NW lag7；14日循环块自助法2000次；q只校正本轮14个验证筛选，未涵盖项目历史上全部尝试。所有验证q均高于0.1，不能据此宣称显著发现。</p><img src="open_interest_research.png" alt="全部候选两个延迟与两个时期净值">'
    html += '<div class="scroll">' + table(screen) + '</div>'
    html += '<h2>是否提供独立于资金费率的收益</h2><p>以下是在看到筛选结果后执行的描述性检验。每日净收益对同覆盖条件的资金费率策略收益做含截距回归，HAC lag7。截距是日收益，不是年化收益；这项控制不等于控制单币波动、流动性或市场贝塔。配对超额为两策略每日收益之差，不能把它的复利值视为直接可交易组合。删除月份检查只删除已有收益行，不重建仓位。</p>'
    html += '<div class="scroll">' + table(incremental) + '</div>'
    html += '<h2>逐小时限量成交与成本压力</h2><p>事后保留账户拥挤反向与同覆盖资金费率对照，采用60分钟延迟假设，100万美元初始资金。提交量用前一完整小时成交金额限制，成交再受当前小时成交金额1%限制，小时VWAP代理并记在收盘，资金支付由成交前持仓承担。10与30基点均重新运行，未从收益中简单扣常数。残余仓位与实际净敞口单列；真实订单簿冲击、保证金和强平仍未建模。</p>'
    html += '<div class="scroll">' + table(replay) + '</div>'
    html += '<h2>日频对照的成本压力与贡献</h2>'
    html += table(pd.read_csv(out / "oi_daily_cost_stress.csv"))
    html += '<p>逐币贡献详见oi_attribution.csv；为价格/资金支付的算术和，未分摊组合交易费用，不能当作单币可实现净收益。低相关性不能代替显著性；未优化混合权重。</p>'
    html += '<h2>风险评分控制与收益集中</h2><p>以下同样是事后诊断：在同日可用横截面内，将信号排名对成交金额、波动率、以及资金费率排名做回归，再对残差排名构建原组合。这不保证实际持仓风险中性。三项控制后，账户拥挤因子开发期/旧验证期收益为13.94%/18.96%（10基点），−0.34%/14.29%（30基点）；开发期成本稳健性仍不足。贡献最大的三个币种仅按开发期费用前贡献确定，再分别重跑两段；不能选择验证收益更高的剔除版本作为新策略。没有按验证贡献挑剔除名单。</p>'
    html += '<div class="scroll">' + table(risk) + '</div>'
    html += '<h2>长期币种差异，还是拥挤变化</h2><p>在以上结果之后，固定新增4项比较：当前负对数账户比、此前30天自身均值、偏离该均值、偏离值除以此前30天标准差。历史均值与标准差都不含当前小时，720小时窗口至少576个观测，标准差为零则不生成标准化信号。四者共享历史可用条件，故匹配基准开发期收益变为17.11%，不能与前一轮16.09%直接相减。未调窗口、未翻符号、未使用2026。</p>'
    html += '<p>历史水平在开发期/旧验证期为17.06%/2.16%（10基点）；标准化变化为1.28%/24.90%，但30基点下为−17.72%/16.82%。这说明漂亮的验证收益没有对应的跨期稳定性。不能事后在两个时期切换两种信号。这些额外比较也不受原14筛选q值覆盖，未宣称任何新增显著发现。</p>'
    html += '<img src="account_components.png" alt="账户水平与自身历史偏离的跨期比较"><div class="scroll">' + table(components) + '</div>'
    html += f'<h2>证据边界与复现</h2><p>计划SHA-256：<code>{protocol["plan_sha256"]}</code>；来源指纹：<code>{protocol["source_fingerprint"]}</code>。压缩下载清单可重建来源集合。信号时间来自档案标签加假定延迟，无法证明当时真实发布时点；固定存续币名单仍有选择偏差。新假设需要后续真实采集与尚未使用的时期验证。</p>'
    html += '<p>公式与来源讨论见docs/OPEN_INTEREST_STUDY.md。依次运行download_metrics.py、audit_metrics.py --cache、research_open_interest.py、audit_open_interest.py、replay_open_interest.py、stress_open_interest.py、research_account_components.py、report_open_interest.py。所有结果均为研究与模拟，不连接交易账户。</p></html>'
    (out / "open_interest_report.html").write_text(html, encoding="utf-8")
    print("Saved complete OI report, figure and compressed source manifest", flush=True)


if __name__ == "__main__":
    main()

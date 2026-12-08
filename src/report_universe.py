"""Build a reproducible comparison of the expanded-universe experiments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "outputs"
    tags = ["universe50_top15", "universe50_top40", "universe50_no_majors"]
    results = pd.concat([pd.read_csv(output / f"{tag}.csv").assign(scenario=tag)
                         for tag in tags], ignore_index=True)
    validation = results.loc[results.split == "validation"].copy()
    ordered = validation.sort_values("p_one_sided_approx").index
    p = validation.loc[ordered, "p_one_sided_approx"].to_numpy()
    validation.loc[ordered, "q_across_39"] = np.minimum.accumulate(
        (p * len(p) / np.arange(1, len(p) + 1))[::-1]
    )[::-1].clip(0, 1)
    validation.to_csv(output / "universe50_comparison.csv", index=False)
    coverage = pd.read_csv(output / "universe50_top40_coverage.csv")
    protocol = json.loads((output / "universe50_top40_protocol.json").read_text())
    selected = validation.loc[validation.factor.isin([
        "low_illiquidity_7d", "trend_28d_skip1d", "flow_pressure_7d"
    ]), ["scenario", "factor", "total_return", "sharpe", "max_drawdown", "mean_turnover", "q_across_39"]]
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>50币种扩展研究</title><style>body{font:16px/1.8 system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#234}table{border-collapse:collapse;font-size:14px}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:right}h1,h2{line-height:1.4}</style>
<h1>50币种扩展研究</h1><p>日期：2026-12-03。研究固定公式、固定成本与调仓规则，对比三种币种范围。此前样本已被查看，本报告属于探索性稳健性检查。</p>
<h2>数据覆盖</h2>'''
    html += f'<p>2023–2024研究区间：{protocol["raw_rows"]:,}条小时记录，50个币种，{len(coverage)}个可用月档案。档案内检测到{int(coverage.internal_missing_hours.sum())}个大于1小时的间隔。计算时重新对齐小时网格，不向前填充价格；缺失数据会造成相应滚动指标空缺。持仓收益缺失时程序报错，不按零收益处理。</p>'
    html += '''<p>2023–2025下载清单共1800个请求，1798个档案可用；ARB的2023年1–2月档案不可用。HTTP 404只解释为档案不可用，不自动等同于未上市。该50币种名单为人工固定名单，尚未消除幸存者偏差。</p>
<h2>验证期主要结果</h2><p>收益与回撤为小数，0.10表示10%。top15与top40按过去7天成交金额动态筛选；no_majors先剔除BTC/ETH再选前40。每天调整目标仓位差额的25%，总敞口上限100%，目标净敞口零；单边成本10基点。未计借币费、资金费与市场冲击。</p>'''
    html += selected.to_html(index=False, float_format=lambda x: f"{x:.4f}")
    html += '''<h2>结论</h2><p>低成交冲击在扩大币种池后失稳，不再列为首选。28日趋势跳过最近1日，在三个范围的验证收益均为正，但开发期优势较弱；主动买单压力在剔除BTC/ETH后改善。两者适合作为后续候选，均未达到“优秀因子”的证据要求。Rank IC与平滑持仓净收益不是同一指标，正IC不保证组合赚钱。</p>
<p>表中q值对本轮13因子×3范围共39次比较进行BH校正。它未覆盖历史全部试验，且p值使用Newey–West t的正态近似，只能作为探索性诊断。全部候选均未通过本轮5%阈值。</p>
<h2>复现</h2><pre>python src/download_history.py --workers 8
python src/search_factors.py --archives --top 15 --tag universe50_top15
python src/search_factors.py --archives --top 40 --tag universe50_top40
python src/search_factors.py --archives --top 40 --exclude-majors --tag universe50_no_majors
python src/report_universe.py</pre><h2>币种</h2>'''
    html += '<p>' + ', '.join(protocol['symbols']) + '</p></html>'
    (output / "universe50_report.html").write_text(html, encoding="utf-8")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()

"""Finite mechanism-based extension with attribution and block-bootstrap uncertainty."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_factors import load_cached_archives
from search_factors import candidates, metrics, simulate

ROOT = Path(__file__).resolve().parents[1]


def make_signals(raw):
    original, close, liquidity = candidates(raw)
    quote = raw.pivot(columns="symbol", values="quote_volume").reindex(close.index)
    buy = raw.pivot(columns="symbol", values="taker_buy_quote_volume").reindex(close.index)
    ret = close.pct_change(fill_method=None)
    pressure7 = 2 * buy.rolling(168).sum() / quote.rolling(168).sum() - 1
    pressure1 = 2 * buy.rolling(24).sum() / quote.rolling(24).sum() - 1
    trend = original["trend_28d_skip1d"]
    path = ret.abs().shift(24).rolling(648).sum().replace(0, np.nan)
    # Median return is a contemporaneously observed cross-sectional market proxy.
    residual = ret.sub(ret.median(axis=1), axis=0)
    volume_ratio = quote.rolling(24).mean() / liquidity.replace(0, np.nan)
    return {
        "baseline_trend28": trend,
        "baseline_flow7": original["flow_pressure_7d"],
        "weighted_flow7": pressure7,
        "flow_acceleration": pressure1 - pressure7,
        "buy_absorption": pressure7.rank(axis=1, pct=True) -
            (close / close.shift(168) - 1).rank(axis=1, pct=True),
        "efficient_trend28": trend / path,
        "market_relative_trend28": residual.shift(24).rolling(648).sum(),
        "volume_confirmed_trend28": trend * volume_ratio.clip(0, 3),
    }, close, liquidity


def bootstrap_mean_interval(series, seed=41):
    """Circular 14-day block bootstrap; exploratory, not selection adjusted."""
    x = series.to_numpy()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x), size=(2000, math.ceil(len(x) / 14)))
    indices = ((starts[:, :, None] + np.arange(14)) % len(x)).reshape(2000, -1)[:, :len(x)]
    means = x[indices].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main():
    raw = load_cached_archives(ROOT / "data")
    raw = raw.loc[raw.index < "2025-01-01"]
    signals, close, liquidity = make_signals(raw)
    times = close.index[close.index.hour == 0]
    opens = raw.pivot(columns="symbol", values="open").reindex(close.index)
    forward = (opens.shift(-25) / opens.shift(-1) - 1).loc[times]
    eligible = liquidity.rank(axis=1, ascending=False, method="first").le(40).loc[times]
    output = ROOT / "outputs"
    rows, quarters, contributions, curves = [], [], [], []
    for name, hourly in signals.items():
        for split, start, end in [("development", "2023-02-01", "2024-06-29"),
                                  ("validation", "2024-07-01", "2024-12-29")]:
            mask = (times >= start) & (times <= end)
            signal = hourly.loc[times[mask]]
            result, positions = simulate(signal, forward.loc[mask], eligible.loc[mask], details=True)
            ci = bootstrap_mean_interval(result.net)
            daily = positions.gross_contribution.groupby(positions.timestamp).sum()
            if not np.allclose(daily.to_numpy(), result.gross.to_numpy()):
                raise AssertionError("Contribution reconciliation failed")
            # Effective holdings IC measures the executed smoothed portfolio,
            # alongside raw signal IC; this is descriptive, not an alpha test.
            pair = eligible.loc[mask] & signal.notna() & forward.loc[mask].notna()
            ic = signal.where(pair).rank(axis=1).corrwith(
                forward.loc[mask].where(pair).rank(axis=1), axis=1).mean()
            by_coin = positions.groupby("symbol").gross_contribution.sum()
            top = by_coin.nlargest(3)
            m = metrics(result.net)
            rows.append({"factor": name, "split": split, **m,
                         "rank_ic": ic, "mean_turnover": result.turnover.mean(),
                         "daily_mean_ci_low": ci[0], "daily_mean_ci_high": ci[1],
                         "top3_gross_sum": top.sum(), "total_gross_sum": by_coin.sum(),
                         "top3_symbols": ",".join(top.index),
                         "p_approx": 0.5 * math.erfc(m["nw_t"] / np.sqrt(2))})
            for quarter, sub in result.groupby(result.index.strftime("%Y-Q") +
                                                result.index.quarter.astype(str)):
                quarters.append({"factor": name, "split": split, "quarter": quarter,
                                 **metrics(sub.net)})
            contributions.append(by_coin.rename("gross_sum").reset_index().assign(factor=name, split=split))
            curves.append(result.reset_index().assign(factor=name, split=split))
    summary = pd.DataFrame(rows)
    idx = summary.loc[summary.split == "validation"].sort_values("p_approx").index
    p = summary.loc[idx, "p_approx"].to_numpy()
    summary.loc[idx, "q_this_round"] = np.minimum.accumulate(
        (p * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1].clip(0, 1)
    summary.to_csv(output / "orderflow_search.csv", index=False)
    stresses = []
    for name in ["efficient_trend28", "baseline_trend28", "baseline_flow7"]:
        split_row = summary.loc[(summary.factor == name) & (summary.split == "validation")].iloc[0]
        top3 = split_row.top3_symbols.split(",")
        mask = (times >= "2024-07-01") & (times <= "2024-12-29")
        for scenario, excluded, cost in [
            ("cost20bps", [], 20), ("cost30bps", [], 30),
            ("exclude_top3_posthoc", top3, 10),
            ("exclude_BTC_ETH", ["BTCUSDT", "ETHUSDT"], 10),
        ]:
            cols = close.columns.difference(excluded)
            allowed = liquidity[cols].rank(axis=1, ascending=False, method="first").le(40).loc[times[mask]]
            result = simulate(signals[name].loc[times[mask], cols], forward.loc[mask, cols], allowed,
                              cost_bps=cost)
            stresses.append({"factor": name, "scenario": scenario,
                             "excluded": ",".join(excluded), "cost_bps": cost,
                             **metrics(result.net)})
    stress_table = pd.DataFrame(stresses)
    stress_table.to_csv(output / "orderflow_stress.csv", index=False)
    pd.DataFrame(quarters).to_csv(output / "orderflow_quarters.csv", index=False)
    pd.concat(contributions).to_csv(output / "orderflow_contributions.csv", index=False)
    pd.concat(curves).to_csv(output / "orderflow_curves.csv.gz", index=False)
    (output / "orderflow_protocol.json").write_text(json.dumps({
        "factors": list(signals), "universe": sorted(raw.symbol.unique()),
        "screen": "top40, daily, 25% partial adjustment, gross cap1, cost10bps",
        "inference": "NW lag7; circular block bootstrap length14, draws2000, seed41",
        "limitations": "Reused validation; q within round only; excludes borrow/funding/impact; fixed universe",
    }, indent=2), encoding="utf-8")
    print(summary.loc[summary.split == "validation"].sort_values("sharpe", ascending=False).to_string(index=False))
    report = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>订单流与趋势研究</title>
<style>body{font:16px/1.8 system-ui;max-width:1300px;margin:40px auto;padding:24px;color:#234}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ccc}h1,h2{line-height:1.4}</style>
<h1>订单流与趋势：第三轮探索</h1><p>50币种固定名单；2023年2月至2024年6月开发，2024年7月至12月验证；动态流动性前40；每天25%部分调仓；总敞口上限100%；单边成本10基点。重复使用的验证集不具有新样本外证明力。</p>
<h2>候选定义</h2><p>baseline_trend28：28日趋势跳过最近1日；baseline_flow7：7日逐小时主动买单比例的平均；weighted_flow7：按成交金额加权的7日买方压力；flow_acceleration：1日压力减7日压力；buy_absorption：7日压力排名减7日涨幅排名；efficient_trend28：跳过最近1日的28日涨幅除以对应648小时绝对收益率之和；market_relative_trend28：相对于逐小时市场中位收益的累计残差；volume_confirmed_trend28：趋势乘最近1日与7日成交金额比，比例上限3。</p>
<h2>开发与验证结果</h2><p>收益、回撤和区间均为小数。日均收益置信区间为14日循环块自助法，2000次，种子41，不含选优校正。q值只覆盖本轮8个验证假设。</p>'''
    report += summary[["factor", "split", "total_return", "sharpe", "max_drawdown", "rank_ic",
                       "daily_mean_ci_low", "daily_mean_ci_high", "q_this_round"]].to_html(index=False, float_format=lambda x: f"{x:.4f}")
    report += '<h2>验证期压力检验</h2><p>剔除前三大贡献币是根据验证结果选择的事后敏感性诊断，不能作为新策略。币种被剔除后重新构建可用币种中的流动性前40与仓位。</p>'
    report += stress_table.to_html(index=False, float_format=lambda x: f"{x:.4f}")
    report += '<h2>季度与归因</h2>'
    report += pd.DataFrame(quarters).loc[lambda d: d.factor == "efficient_trend28"].to_html(index=False, float_format=lambda x: f"{x:.4f}")
    report += '<p>候选尚未满足稳定Alpha标准。趋势效率开发期为负，验证利润主要集中于2024年第四季度及少数币；所有候选的块自助日均净收益区间均跨零。未计借币费、资金费与市场冲击；固定币种选择偏差仍存在。完整逐币毛贡献另存orderflow_contributions.csv，贡献和与组合毛收益逐日核对；贡献数值为收益率算术和，不能当作复利收益相加。</p></html>'
    (output / "orderflow_report.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

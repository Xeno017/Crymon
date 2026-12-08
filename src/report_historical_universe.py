"""Report historical-universe omissions without inventing trading exits."""
from __future__ import annotations

import hashlib
import json
import zipfile

import matplotlib.pyplot as plt
import pandas as pd

from research_derivatives import ROOT


def main():
    plt.switch_backend("Agg")
    out = ROOT / "outputs"
    inventory = json.loads((out / "historical_universe_protocol.json").read_text())
    prices = json.loads((out / "historical_prices_content_protocol.json").read_text())
    if inventory["status"] != "completed" or inventory["scope"] != "all USDT archive prefixes":
        raise ValueError("Incomplete historical instrument inventory")
    months = pd.read_csv(out / "historical_prices_months.csv")
    symbols = pd.read_csv(out / "historical_prices_symbols.csv")
    files = pd.read_csv(out / "historical_prices_content.csv")
    directory = pd.read_csv(out / "historical_universe_inventory.csv")
    objects = pd.read_csv(out / "historical_universe_objects.csv.gz")
    pages = pd.read_csv(out / "historical_universe_pages.csv")
    fixed_activity = files.loc[(files.status == "parsed") & files.in_fixed50 & files.positive_quote_rows.gt(0)].groupby("month").symbol.nunique()
    months["fixed50_positive_quote_instruments"] = months.month.map(fixed_activity).fillna(0).astype(int)
    for frame, path in [(files, "historical_prices_content_snapshot.csv.gz"),
                        (pages, "historical_universe_pages_snapshot.csv.gz")]:
        frame.to_csv(out / path, index=False, compression={"method": "gzip", "mtime": 0})
    # Preserve exact retrospective directory responses, independently hashed.
    with zipfile.ZipFile(out / "historical_universe_directory_evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for page in pages.itertuples(index=False):
            path = ROOT / "data/inventory/historical_universe" / page.file
            if hashlib.sha256(path.read_bytes()).hexdigest() != page.sha256:
                raise ValueError("Historical directory snapshot changed")
            z.write(path, page.file)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(months.month, months.archive_instruments, label="Archives parsed")
    ax.plot(months.month, months.positive_quote_instruments, label="At least one positive-quote bar")
    ax.plot(months.month, months.fixed50_positive_quote_instruments, label="Original fixed50: positive quote")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Distinct instrument names, not unique underlying coins")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.2)
    ax.legend()
    ax.set_title("Retrospective2023-2024 archive inventory; NOT a tradable-universe backtest")
    fig.tight_layout()
    fig.savefig(out / "historical_universe_coverage.png", dpi=150)
    plt.close(fig)
    def table(frame):
        return frame.to_html(index=False, float_format=lambda x: f"{x:.4f}")
    historical = directory.loc[directory.study_archive_months > 0]
    active = symbols.loc[symbols.positive_quote_rows > 0]
    lag = symbols.copy()
    lag["hours_after_last_positive_quote"] = (pd.to_datetime(lag.last_observed_bar, utc=True) -
        pd.to_datetime(lag.last_positive_quote_bar, utc=True)) / pd.Timedelta(hours=1)
    lag = lag.sort_values("hours_after_last_positive_quote", ascending=False)
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>历史合约名单与选择偏差审查</title>
<style>body{font:16px/1.8 system-ui;max-width:1400px;margin:35px auto;padding:24px;color:#234}table{border-collapse:collapse;font-size:12px}th,td{padding:7px;border:1px solid #ddd}.scroll{overflow:auto}img{width:100%}.note{padding:18px;background:#fff2d6}</style>
<h1>历史合约范围：50币名单遗漏了什么</h1>
<p class="note">这份报告只审查数据覆盖和选择偏差，没有计算扩展名单的因子收益。384个历史档案名称不等于384个可交易币种；下架、改名、最后有效成交与退出结算仍需单独核实。原50币结果保留，但不能据此声称已经消除存续偏差。</p>'''
    html += f'<p>已分页查询{inventory["usdt_archive_prefixes"]}个USDT名称目录，{len(historical)}个在2023–2024至少有一个非零大小小时档案，{inventory["omitted_from_fixed50"]}个不在原50名单。合计{len(objects):,}个源月档，内容审查状态：{prices["status"]}，错误{prices["content_errors"]}份。</p>'
    html += f'<p>读取{prices["source_rows"]:,}条小时记录，其中{prices["zero_quote_rows"]:,}条成交金额为零；{prices["all_zero_quote_archives"]}份档案全月成交金额为零。至少一个成交金额为正小时的历史合约名称共{len(active)}个，其中{int((~active.in_fixed50).sum())}个在原名单之外。正成交金额仍不证明当时可按模型价格成交。</p>'
    html += '<img src="historical_universe_coverage.png" alt="档案名称与非零成交量合约数量比较"><h2>每月档案与活动记录</h2>' + table(months)
    html += '<h2>档案延伸超过最后非零成交时点的例子</h2><p>以下差值只描述档案数据，不能当作交易所下架日期。零成交或价格冻结记录不能提供免费的退出成交。</p><div class="scroll">' + table(lag.head(25)) + '</div>'
    html += '<h2>历史名称与源内容</h2><p>改名前后名称保持独立；合约倍数名称、指数篮子等也不能直接当成独立基础币。未按事后“是否完整存续”删除合约来伪造无偏名单。</p><div class="scroll">' + table(historical.merge(symbols, on=["symbol", "in_fixed50"], how="left")) + '</div>'
    html += '<h2>复现与下一道门槛</h2><p>依次运行inventory_historical_universe.py、download_historical_universe.py、audit_historical_prices.py、report_historical_universe.py。目录原始XML保留在单独的证据压缩包；源月档下载核验官方SHA-256与ZIP CRC，审查前再比对下载摘要。XML摘要与ETag都不能替代档案内容核验。</p><p>在扩展策略回测之前，仍须补齐资金费率、标记价、历史合约规则、下架/迁移公告和真实退出窗口。成员资格应只用当时过去的数据构建；未观察到的未来收益不得变成零收益，也不得用未来完整性来筛选存活币种。后续复用2023–2024仍是探索，不产生新样本外成绩。</p>'
    html += '<p>官方来源：<a href="https://data.binance.vision/?prefix=data/futures/um/monthly/klines/">公开档案目录</a>；<a href="https://github.com/binance/binance-public-data">数据格式与校验说明</a>。目录是当前回溯快照，不能证明历史发布时点。</p></html>'
    (out / "historical_universe_report.html").write_text(html, encoding="utf-8")
    print("Saved historical-universe report, coverage figure and exact directory evidence", flush=True)


if __name__ == "__main__":
    main()

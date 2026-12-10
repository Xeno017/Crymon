# Crymon 因子研究更新：2026-12-10

**尚无因子通过稳定性门槛。** 下列是历史模拟与数据核验，不是实盘业绩。合格前瞻决策数为 **0**；本更新不修改信号注册表、纸上交易配置或下单逻辑。

## 历史因子筛查

### 五信号等权：2025 为正，跨年失败

28 日相对趋势、低特质波动、低特质偏度、成交额加速与低资金费分别排名后等权。下表为等风险约束下的非重叠周、净额换仓，计入实际结算费率（结算名义采用同小时标记价代理）与单边 30 bps 压力。

| 历史段 | 周数 | 费后 bps/周 |
| --- | ---: | ---: |
| [2024](results/factor_screen_20261210/equal_2024.csv) | 52 | -62.75 |
| [2025 上半年](results/factor_screen_20261210/equal_models_2025h1.csv) | 25 | +59.22 |
| [2025 下半年](results/factor_screen_20261210/equal_2025h2.csv) | 25 | +114.00 |
| [2026 年 1–11 月](results/factor_screen_20261210/equal_2026_jan_nov.csv) | 47 | -78.58 |

2024 和 2026 段即使不扣交易费仍为负。2025 上半年同数据的 Ridge、XGBoost 分别为 −41.50、−11.98 bps/周，没有超过等权；2025 下半年等权最好三周贡献约 74% 的总收益。2026 年六月月档缺 6 月 29 日 24 个小时，另用 [12 份官方同日标记价档](results/factor_screen_20261210/mark_20260629_evidence.csv) 核验相同字段和时点，没有插值。这些是先后不同的历史日期段，不是前瞻。

### 52 周高点锚定：换手确实低，收益不稳

根据[加密资产锚定原论文](https://doi.org/10.1016/j.jbankfin.2025.107592)，测试价格距过去 364 天高点的相对位置，即 **收盘价 / 过去 52 周最高成交价**。这是从聚合币价迁移到 Binance USD-M 永续的检验，不是原论文复现。规则先锁定，周一 00:00 UTC 形成，02:00 用历史小时开盘代理执行，BTC beta 与美元中性；28 日和 364 日动量是相同条件的对照。

- 103/103 个共同周。每边 30 bps 压力下平均 **+4.88 bps/周**，2024 为 −0.74、2025 为 +10.61；两年的下半年均负，去掉最好三周后为 −11.10。
- 对同风险 28 日动量的 +16.11 bps/周中，+14.59 来自模型里的换手成本差。相对两个动量对照的配对四周块区间都跨零。未通过门槛。
- [规则](results/factor_screen_20261210/anchor52_protocol.md) · [逐周结果](results/factor_screen_20261210/anchor52_weeks.csv) · [分段与区间](results/factor_screen_20261210/anchor52_summary.txt) · [持仓账本独立核对](results/factor_screen_20261210/anchor52_ledger_check.txt)。逐周结果中 1h 成交额仅作初筛，不是盘口容量或实际成交。

### 其他结果

- **卖压吸收与 OI：** 延长到 39 个共同日期后，60 / 120 分钟两个时间假设在单边 10 bps 下分别 −18.03 / −7.97 bps/日。54 份分钟档上的另一条先跌后企稳规则无合格触发；不能以普通跌势对照补样本。
- **资金费：** 异常结算后的日频规则在 365 日、单边 10 bps 下 −10.02 bps/日；低换手的周频 carry 在 78 周、单边 30 bps 下 −19.73 bps/周。收到了资金费不等于总收益为正。
- **风险预测：** [HAR-RV](https://doi.org/10.1093/jjfinec/nbp001) 在 [2025 年末 92 天](results/factor_screen_20261210/har_2025.csv)和 [2026 年 10–11 月 61 天](results/factor_screen_20261210/har_2026.csv)的 QLIKE 均优于直接沿用前日。2026 相对 EWMA 的优势去掉最高波动日后区间跨零，仅保留为风险测量原型，不作方向信号。

## 历史币池和强平来源

- [退市证据](results/factor_screen_20261210/official_negative_evidence.csv)覆盖 26 个合约、28 条公告版本。既有固定 50 币池一个也未覆盖。这些是按公告确定的负面证据，不是完整的历史可交易名单；归档里有成交也不能替代当时的交易所状态。
- [同码重上分段](results/factor_screen_20261210/instrument_episodes.csv)把 AERGOUSDT 拆成两个合约期；[迁移对照](results/factor_screen_20261210/migration_lineage.csv)明确 MATIC/POL、FTM/S、KLAY/KAIA 不拼价格或持仓。
- [Binance 公开强平快照](https://github.com/binance/binance-futures-connector-python/blob/main/binance/websocket/um_futures/websocket_client.py)每币每秒最多推送一条。收到的 3 条快照只能证实对应公开事件；一个同价同向的普通成交邻近记录在数量和共享标识上不能确认同一订单。两次正常短采集的 42 个币种×15 秒窗口均无可见已成交标签，随后数次连接超时。既不能推断没有强平，也不能用断档当作负样本；三币窗口共享时间，不是 42 个独立事件。
- [离线覆盖审计](../src/audit_force_label_coverage.py)验证收包时间、订阅确认、原始哈希和单币连续成交，检查同币成交 ID 重复，区分接收稀疏与“未见标签”。参见[数据协议及纸上假设](results/factor_screen_20261210/force_label_coverage_protocol.md)。接受窗口不代表强平消息全量，也不代表可成交。命令参数是每次连接单独保存的目录，目录内需要 `receipt.json` 和 `raw.jsonl`；不跨连接补数据。

```bash
python src/audit_force_label_coverage.py path/to/capture_session
```

## 后续门槛

研究继续以预先冻结的假设、同成本同风险朴素对照、费用和容量压力、跨区间一致性为准。只有达到这些条件，并积累至少 180 个未用于调参、可核价和资金费的真正前瞻纸上决策后，才重新评估能否晋级。未通过的结果留档，不靠合并日期或降低门槛挽救。

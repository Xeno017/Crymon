# Crymon research priorities

Primary question: can post-shock liquidity recovery explain **absolute**,
cost-aware long-only rebound after a calm range? Retain the cross-sectional
studies as historical benchmarks, but don't restart broad factor screening
or optimize XGBoost against consumed dates.

| Priority | Work | Status and acceptance gates |
| --- | --- | --- |
| P0 | Price-path baseline | One-asset, down-break-only event ledger keeps formed decisions even if entry, exit, or intervening data is unobservable. Strictly prior features. Separate ordinary-shock comparison group; not a matched profitability claim. |
| P0 | Historical altcoin admission | Enumerate 2024–2026 candidates but use exchange/product/symbol and instrument episode. Require timestamped status, known-at evidence and executable exit rules; a price archive is not trading permission. Admit by slices, download minute/prints only for preselected windows. No revived cross-sectional ranking. |
| P0 | Test discipline and provenance | 2026 historical data is consumed; no untouched test start or prospective registry currently assigned. Minute-level archive data, modeled receipt time and actual receipt time stay distinct. Keep failed, missing and partially observable events. |
| P1 | Actual executed flow and book resilience | Assess signed trade imbalance and bid/ask recovery in bounded, gap-free windows. Use fixed decision clock and separately matched controls. No missing tags mapped to zero; no P&L from transport probes. |
| P1 | Transparent regimes and dashboard | Start from simple observable BTC trend/volatility and liquidity indicators. Separate tags by as-of availability; compare within rolling windows. The offline readout remains; the local interactive workbench adds event filters and optional ML training. It is not a deployed service. |
| P1 | Extreme Altcoin Lab | Keep failed and ordinary coins as controls; their later 10×/100× labels must never define earlier eligibility. Only join data whose same-time coverage is audited. |
| P2 | Model and engineering | Actual-model synthetic smoke CI and dashboard control tests use the dependency lock; independent feature ablation and probability calibration remain pending. A green synthetic smoke test is not a historic rerun or alpha result. No HMM, neural nets, or hyperparameter search before evidence. |

The frozen archive has one [CLI for task/path search and full ZIP-member
verification](research/2026-12-12/README.md#按实验检索和完整性核验). This does
not rerun experiments; environment pins and automated rerun recipes are
separate work.

## What counts as progress

1. A reproducible research decision has an explicit observed-at timestamp,
   source hash, asset episode, signal version and predeclared outcome clock.
2. Freeze event/cost rules and genuinely unseen evaluation before observing
   outcomes. Keep no-entry, no-exit and incomplete paths distinct; their
   prices are not zeros and are not an excuse for deleting decisions.
3. A usable paper strategy must clear fees, slippage, relevant funding,
   capacity, chronological stability and a comparable benchmark. Do not
   reinterpret a historical screen after seeing it. No live orders.

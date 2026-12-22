# Persistent pressure after controls and the mix75 freeze

## Decision record · 2026-12-22

Freeze the exploratory mix75 benchmark at [dec1760](https://github.com/Xeno017/Crymon/tree/dec1760d951653ff91126e8d7313b1da44a5789d). Use the pinned net_alpha_transfer.models and recent execution settings with the [diversification study](DIVERSIFICATION.md). Daily decisions, 75% dispersed 14-day flow and 25% 28-day trend, seven sleeves, 1.25% combined target cap, fixed 10,000 USDT and the original minute participation, impact, funding and missing-data reserves. No live orders.

Forward status **pending**. Only prospective decisions timestamped before execution on or after 2026-12-23 UTC count. Never backfill missed decisions. Record universe and input fingerprints, targets, fills, unfilled amounts and cash movements. Compare the unchanged model to its two legs after 90 recorded days. Report net return, drawdown, five largest contributors, beta and cost stress. Disclose gaps and start a separate version for rule changes. The historical estimates below cannot qualify as forward results.

## Does order flow survive controls?

Run `python src/pressure_fmb.py` with signals.parquet and execution.parquet from the original research cache. The daily cross-sectional regression uses an intercept and centered percentile ranks. The response is the gross simple price return between 01:00 UTC quotes in basis points. A coefficient measures a full percentile-range change. It is not portfolio P&L. The second specification controls for prior 1, 7 and 28 day returns, log liquidity, 14-day volatility and estimated beta. Both use the same complete rows.

| Horizon | Dates | Raw slope (t) | Controlled (t) | 2025 controlled (t) | 2026 controlled (t) |
|---|---:|---:|---:|---:|---:|
| 1 day | 698 | 29.24 (3.04) | 21.05 (2.32) | 10.19 (1.18) | 32.95 (2.02) |
| 7 days | 692 | 162.64 (2.90) | 132.23 (2.54) | 71.69 (1.17) | 199.81 (2.38) |

Entry dates start January 2025. Exits end November 30, 2026. Annual splits use entry year. Newey-West t statistics use 14 lags on the daily slope series. Complete-case exclusions total 17 and 109 asset-dates respectively. Missing exits can bias these estimates. No correction for prior searches, no market-cap control, no transaction costs in this diagnostic. The pooled association warrants prospective study. The weaker 2025 results preclude a claim of stable independent alpha.

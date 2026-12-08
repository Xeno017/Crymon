# Crymon: next factor research program

Status: research design written 2026-12-08. No new candidate in this document has a verified profit claim. The 2025 and 2026 historical test periods have already been inspected and cannot be reused as fresh validation.

## What the sources imply

1. Liu, Tsyvinski and Wu find crypto market, size and momentum factors in a broad spot-asset universe. This motivates a market-relative momentum control, but does not establish that a daily USDT perpetual portfolio survives funding and execution costs. [NBER working paper](https://www.nber.org/papers/w25882).
2. He, Manela, Ross and von Wachter model perpetual prices with funding and trading-cost bounds, and report that deviations can converge. This motivates testing a directly measured spot/perpetual premium and an executable matched-leg hedge. A measured premium is not a free arbitrage profit. [Paper](https://arxiv.org/abs/2212.06888).
3. Chi and coauthors document basis and basis–momentum effects in cryptocurrency futures. Their large historical annualized returns are a hypothesis source, not a forecast for our venue, period, liquidity filter or cost model. [Author-hosted paper](https://api.repository.cam.ac.uk/server/api/core/bitstreams/50f9c065-2731-4ab3-bba9-3ec4dcfc7ef7/content).
4. Ruan and Streltsov find increased spot volume but wider spreads around funding hours. This is a reason to test adverse execution around settlement, not to assume a funding payment is collectable without price risk. [Paper](https://qihongruan.github.io/papers/perpetuals_revision_v3-27.pdf).
5. A public, independently authored code study includes delisted contracts and reports regime changes, weak 24-hour funding price prediction, and little benefit from adding open-interest conditions. Its claims are not independently replicated here; its design is a useful adversarial benchmark for Crymon's fixed-survivor sample. [Code and results](https://github.com/OctopusTakopi/funding-rate-alpha).
6. Binance publishes monthly/daily USD-M futures klines, mark, index and premium-price archives, with checksums. These provide an auditable path to basis and execution inputs. [Official archive tools](https://github.com/binance/binance-public-data/blob/master/python/README.md).

## Three finite, competing hypotheses

All features use information received before the decision. Score direction and windows below are fixed before new return evaluation. Historical bars indexed UTC00 complete at UTC01, when the daily decision and historical entry proxy occur; the prospective implementation enters no earlier than UTC02 after a completed capture. These execution assumptions are reported separately.

**H1 — settled funding carry, existing control.** Rank the negative mean of settled funding per hour over 168 completed hours. Long lower funding and short higher funding on the eligible top 40. The baseline already exists and failed its full 2026 statistical gate; it remains a control, not an approved strategy. Decompose price, payment and costs every time.

**H2 — premium dislocation, genuinely distinct source.** For each coin, use the official premium-index hourly series to compute the median of the last 24 *completed* hourly premium observations, minus its own trailing 30-day median calculated strictly before the latest 24 hours. Test the sign `-dislocation` as a mean-reversion *price* score. Separately test a matched-quantity long-spot/short-perpetual hedge only when observed positive premium and trailing settled funding jointly exceed a predeclared two-leg fee, spread and financing hurdle. Report both legs and funding cash flow; never translate premium directly into an assumed realized return. Exact archive field semantics and source availability must be audited before running H2.

**H3 — market-relative medium momentum, independent control.** Sum each coin's completed hourly log return less the contemporaneous cross-sectional median over days 28 through 2 before decision, excluding the most recent 24 hours. Rank positive residual momentum. Existing trend experiments were unstable; this definition tests the literature mechanism under the same futures cost model, not an optimized grid. Compare with H1 on a matched asset/date mask.

Open-interest growth and taker flow are **risk diagnostics only** for this round. Our OI×aggressive-flow contrarian scores failed both historical splits. Conditioning H1–H3 on OI after seeing new results would be another selected hypothesis, so no such switch is permitted by this protocol.

## Portfolio proposal and decision gate

Start with three separately reported paper sleeves, not an equal-weight composite. H1 and H3 are dollar-neutral futures books with gross exposure at most 1, 25% daily target adjustment, a per-asset cap and the existing 1% hourly participation replay. H2's hedge has matched base units and a separately limited gross notional; spot financing and borrow feasibility are explicit. Any sleeve abstains when required data, source timestamp, market status, executable spread or funding history fails validation. No live order routing is authorized.

Report 10 and 30 basis points one-way plus a measured-spread stress. Every sleeve must show price, funding, fees, financing, turnover, drawdown, month and asset attribution, zero-position days, and forced-close residuals. Compare H2 and H3 incrementally with the same-date H1 control; compare H2 hedge with cash/collateral yield as well. Use a dynamic listing-aware universe and retain delisted assets; results on the present fixed 50 are diagnostics only.

Reject a sleeve if it is negative at 30 bps in either historical development or reused validation, if its incremental block-bootstrap lower bound against its matched control is not above zero, if its profits depend on a few assets/months, or if execution leaves material residuals. These are **research filters**, not p-values proving discovery: the old periods and 2026 have been repeatedly viewed. A portfolio can be called promising only after at least 180 genuinely prospective daily decisions under a frozen, source-verifiable protocol and independent paper fills. No allocation to live capital follows automatically.

## Build order

1. Audit official premium-index files for 50 symbols and determine event time and quote units. Preserve SHA-256 and archive CRC; reject ambiguous timestamps.
2. Reconstruct a listing-aware eligibility universe, including delistings, then rerun H1–H3 on identical eligible dates/assets.
3. Replay both spot and perpetual legs with spread, funding, margin and residual orders. Publish negative results as well as positive ones.
4. Establish a reliable public-data capture route, freeze the decision protocol and collect 180 prospective decisions before selecting a composite weight or claiming a tradable edge.

The project's immediate value is a falsifiable comparison between funding carry, measured basis dislocation and independent price momentum, with explicit source and execution controls. It does not rely on adding many correlated indicators to make a backtest look stronger.

### Completed source pilot, 2024-01

All 50 configured USD-M premium-index monthly archives passed the official SHA-256 and ZIP CRC checks. Each has exactly 744 unique, ordered hourly observations on the January 2024 UTC grid and finite premium closes. The median across coin-level median premiums is zero; the full observed range is -0.00862909 to +0.00453251. Every premium-index archive reports zero `quote_volume`, so liquidity must come from the independently verified futures trade klines. This proves source coverage for one month only; it is not a factor-return result. See [manifest](results/premium_index_pilot.csv), [coverage](results/premium_index_pilot_coverage.csv) and [protocol](results/premium_index_pilot_protocol.json).

### H2 historical result: rejected

The full 2023–2024 pull requested 1,200 premium-index month/symbol archives: 1,198 verified and two ARB pre-listing months unavailable. The fixed 24-hour versus prior-30-day mean-reversion score returned **-14.48% in development and -0.22% in reused validation** at 10 bps one-way; at 30 bps it returned -31.53% and -8.06%. The matched seven-day funding control returned +0.26% and +19.45% at 10 bps on this common source mask. The candidate's paired daily excess over the control was negative in both periods, although both 14-day bootstrap intervals crossed zero. The candidate is rejected for net losses and lack of incremental evidence. Do not flip its sign or optimize its window using these outcomes. See [full source manifest](results/premium_index_2023_2024.csv), [returns](results/premium_dislocation.csv), [incremental test](results/premium_dislocation_incremental.csv) and [protocol](results/premium_dislocation_protocol.json).

The source audit and failed candidate still have operational value: premium-index history can measure dislocation and funding-hour execution stress, but the premium-index `quote_volume` field is unusable for liquidity. H2's *matched-leg hedge* is a different, untested proposal and must not inherit the failed score's result or claim profitability.

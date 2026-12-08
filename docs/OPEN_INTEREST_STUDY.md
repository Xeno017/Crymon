# Open-interest study: protocol and data status

Status: full50-asset download, source audit and fixed7-candidate screen complete.
No new candidate meets a robust-alpha standard. The account-crowding candidate
merits further research, with weak statistical evidence and no fresh holdout.

## Hypotheses fixed before return evaluation

- Seven-day funding carry as a matched-coverage control.
- One-day and seven-day OI quantity deleveraging (negative log growth).
- Carry rank interacted with seven-day OI growth rank.
- Contrarian account long/short ratio.
- Top-trader position ratio minus broad account ratio, both in logs.
- Negative log source-declared OI value divided by trailing24h quote turnover.

These are seven candidates including the control. Signs will not be flipped
using validation results. No2026 data enters the study. Development and
validation are the already-used2023–2024 splits; these are exploratory results,
not a new holdout. The economic interpretations remain hypotheses.

The funding/OI interaction ranks only the observable top40 universe and centers
funding ranks by their actual cross-sectional mean. Equal funding scores imply
zero interaction; otherwise a rank-offset artifact could masquerade as OI alpha.

## Point-in-time assumptions

Five-minute create_time labels are shifted by10 or60 minutes as assumed
availability times. A snapshot must be available by the close of the signal
hour and no more than20 minutes stale after its assumed availability. Invalid
nonpositive values are withheld, not filled from older positive snapshots.
Only identical duplicate labels are deduplicated; conflicting values abort.
All candidates and the carry benchmark share complete-case observable coverage.
Cross-sections with fewer than10 eligible assets are not traded.

These lags are sensitivity assumptions, not proof of actual historical
publication times. The archive's historical unit/valuation provenance is also
partly unconfirmed. Quantity growth is within-asset; source-declared notional
ratios are only proxies. A retrospective archive cannot establish live delivery.

Primary-source repository discussions (user reports, not formal exchange
confirmations): [frequency #211](https://github.com/binance/binance-public-data/issues/211),
[label semantics #491](https://github.com/binance/binance-public-data/issues/491),
[units/provenance #509](https://github.com/binance/binance-public-data/issues/509).

## Pilot observed evidence

Ten assets, January2024:310 daily archives verified against official SHA-256
and ZIP CRC;89,280 source snapshots. No conflicting labels were found. Mean
positive-OI and all-five-field hourly coverage was100% for10-minute assumed
availability and99.8656% for60-minute availability. The latter loses the first
hour without a prior-day source file. Coverage is not evidence of predictability.

## Full workflow

```bash
python src/download_metrics.py --workers 12
python src/audit_metrics.py --cache
python src/research_open_interest.py
python src/audit_open_interest.py
python src/replay_open_interest.py
python src/stress_open_interest.py
python src/research_account_components.py
python src/report_open_interest.py
```

The expected manifest has36,550 unique symbol-day requests for50 assets and
731 days. The research command verifies the exact request keys and completed
statuses before evaluation. Unavailable archives remain unavailable and do not
become fabricated data. The auditor streams one asset at a time to limit memory.

Cached features are tied to a canonical fingerprint of symbol/day/status and
archive SHA-256 values, plus dates, symbols and timing assumptions. Completion
cannot be faked by duplicate manifest rows. Reordering the same manifest does
not invalidate a cache, but changed source digests do. The feature-cache audit
also checks that parsed archives exactly match verified requests.

An early source-only audit of the first five fully downloaded assets covered
1,051,973 snapshots over2023–2024. Mean all-field hourly coverage was99.8780%
under10-minute availability and99.8564% under60-minute availability. This was
not a return screen and cannot support an alpha claim.

The screen uses unchanged daily25% partial adjustment, gross target1/net0,
actual observed funding cash flows,10bps one way, and matched coverage.
Newey-West inference, block bootstrap and BH across14 timing/candidate screens
are complete. No validation q is below0.1. These corrections cover this round
only, not the project's cumulative strategy search.

## Full-source findings

36,550 requests completed:36,459 verified and91 unavailable, with zero failed
requests. Unavailable does not mean zero observations. Cache contents matched
the verified manifest exactly. Mean all-field hourly coverage was99.6563% under
10min assumed availability and99.6361% under60min. These remain publication-lag
assumptions, not proven historical availability.

At60min, daily theoretical10bps cumulative net returns were:

| Candidate | Development | Reused validation |
|---|---:|---:|
| Funding carry control | +5.82% | +19.49% |
| OI deleveraging1d | -2.29% | -1.56% |
| OI deleveraging7d | +1.94% | +1.31% |
| Carry x OI growth | +2.76% | +16.94% |
| Account crowding contra | +16.09% | +17.72% |
| Top position minus accounts | +6.05% | -2.81% |
| OI/turnover contra | -15.55% | +15.47% |

Account crowding is minus log broad-account long/short ratio. Low ratios get
long exposure and high ratios short exposure. Its price-only RankIC was negative
in both periods despite positive portfolio returns; smoothed holdings, magnitude
effects and funding mean this cannot be treated as strong price prediction.
Its bootstrap mean-return intervals span zero in both periods and both lags.

## Post-screen increment and execution diagnostics

All7 candidates retain paired excess and return-spanning diagnostics. For account
crowding,10/60min development correlations with matched carry are0.174/0.177;
validation0.376/0.382. HAC t statistics on the spanning intercept are0.96/1.00
and1.01/0.95. Low correlation is promising diversification evidence, not proof
of significant alpha. At60min it beats carry in8/17 development months and3/6
validation months. Deleting any one month leaves positive total returns, but
does not rebuild positions or remove other forms of concentration.

After the screen, account crowding and matched carry were checked with the
existing hourly ledger at1m USDT capital,1% hourly quote-volume caps and60min
assumed availability. Four original10bps daily curves were reproduced within
1e-12 before changing execution. Account-crowding hourly net returns:

| Cost one way | Development | Reused validation |
|---|---:|---:|
| 10bps | +15.50% | +18.05% |
| 30bps | +1.73% | +13.69% |

All eight factor/split/cost runs liquidated fully. Account crowding's actual
gross exposure reached111.68% and absolute net exposure6.99% in validation;
target neutrality does not guarantee realized neutrality. Hourly VWAP remains
a proxy; margin, liquidation and order-book impact are not modeled. No new
untouched period was evaluated. No signs or mix weights were optimized.

Complete results, monthly checks, pre-fee asset contributions and protocols are
retained under docs/results. Generate outputs/open_interest_report.html for the
Chinese report and full candidate figure. A compressed full source manifest is
included for reproducibility; raw market archives are not in the source bundle.

## Risk-score and concentration checks

Post-screen daily rank controls for volume and volatility leave account crowding
at+14.03%/+17.47% for development/validation under10bps. Adding settled funding
ranks leaves+13.94%/+18.96%, but30bps changes these to-0.34%/+14.29%. Residual
scores are re-ranked by the portfolio engine; these are score controls, not
enforced portfolio exposure neutrality. No controlled version is promoted.

The three biggest pre-fee development contributors are RUNE, BCH and SOL (the
same set for funding carry). Removing them without replacement changes account
crowding development return from+16.09% to-1.48% at10bps, or-13.49% at30bps.
Validation after removing that development-selected set remains+22.13% at10bps,
which cannot rescue the failed development concentration check or justify choosing
the excluded version. The removal is hindsight for development; it does not use
validation contributions. Complete28-row diagnostics and the pre-evaluation
scenario record are retained. The candidate remains unproven.

## Persistent account differences versus changes

After the preceding findings, four finite hypotheses were fixed: current
minus-log ratio, prior30d own mean, deviation from that mean and deviation
divided by prior30d own standard deviation. Windows exclude the current hour;
720h require576 observations, and zero scale invalidates the z score. No window
or sign was selected using performance. No2026 data enters this comparison.

All four share additional historical availability, so the matched current-level
development return is17.11%, versus16.09% in the broader original screen.
Do not attribute that sample difference to a formula improvement. Median
coverage remains40; development has3 days below10 assets.

| Component | Development10bps | Validation10bps | Development30bps | Validation30bps |
|---|---:|---:|---:|---:|
| Current level, matched | +17.11% | +17.72% | +3.17% | +13.37% |
| Prior30d level | +17.06% | +2.16% | +10.23% | +0.04% |
| Within-asset deviation | +1.19% | +23.33% | -16.89% | +15.86% |
| Within-asset z score | +1.28% | +24.90% | -17.72% | +16.82% |

The slow component and changing component fail in different periods. All mean
bootstrap intervals cross zero. The apparent24.90% validation return is not a
robust discovery; expensive turnover erases development performance. Switching
components retrospectively across periods would leak outcomes. The original
14-screen q correction does not cover these additional hypotheses. No new
significance claim is made. Complete16 results, rank similarity, contributions
and a pre-evaluation scenario record remain in the compact evidence package.

## Large-position crowding follow-up

An additional post-screen hypothesis, negative log top-trader position ratio,
returned +15.20%/+16.02% in reused development/validation at 10bps, falling to
+4.25%/+12.13% at 30bps. Its return correlation with matched funding carry was
0.548/0.681. Paired daily excess over carry was positive in development but
negative in validation; both 14-day block-bootstrap excess intervals cross zero.
The HAC t statistic on the return-spanning intercept was 1.16/0.30. This is
insufficient evidence of independent alpha. Two divergence hypotheses had
negative validation results. See positioning_divergence.csv and
positioning_divergence_incremental.csv; all are post-screen exploratory tests.

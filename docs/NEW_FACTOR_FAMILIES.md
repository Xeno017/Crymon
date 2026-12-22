# New mechanism-led factor screen

**Decision:** reject the four directional candidates as investable factors;
retain one volatility-state variable as an exploratory **risk forecast** only.

## Frozen comparison

Five definitions were added to the common 24-hour, next-open evaluation using
the cached Binance USD-M hourly panel. The point-in-time universe is the top
15 symbols by trailing seven-day mean quote turnover. Decisions use the
completed UTC 00 bar; entry is UTC 01 open and exit UTC 25 open. Development is
2023-02-01 through 2024-06-29; reused validation is 2024-07-01 through
2024-12-29. The cached panel contains 50 contract symbols and 875,191 hourly
rows. These periods
have been inspected repeatedly, and this is not a new holdout.

| Candidate | Mechanism | 2024 H2 mean Rank IC | 14-day block interval | BH q (five candidates) | Long-short return at 10/30 bps |
|---|---|---:|---:|---:|---:|
| Lower-wick rejection, 24h | Repeated lower shadows as possible selling absorption | +0.0253 | -0.0229 to +0.0745 | 0.359 | -10.1% / -18.1% |
| Drawdown from 7-day high | Short-horizon recovery after a local drawdown | -0.0370 | -0.0802 to +0.0011 | 0.954 | +2.0% / -5.3% |
| Attention-weighted momentum | 24h return scaled by recent turnover surprise | +0.0072 | -0.0278 to +0.0439 | 0.573 | -7.1% / -15.8% |
| Taker-confirmed momentum | 24h return times 24h aggressive-buy imbalance | +0.0023 | -0.0361 to +0.0425 | 0.573 | -6.5% / -15.2% |
| Short/long volatility ratio | 24h realized volatility divided by trailing 7-day volatility; predicts magnitude, not direction | +0.0627 vs next-day absolute return | +0.0266 to +0.1025 | 0.0025 | Not a directional portfolio |

All four directional signals have block-bootstrap Rank IC intervals spanning
zero, and all four 30 bps portfolios lose money in validation. The 10 bps
drawdown portfolio gains 2.0%, but turns negative at 30 bps and its IC
uncertainty includes zero. None qualifies for the approval map.

The volatility ratio has a repeatable association with **absolute** next-day
returns in both development (Rank IC +0.0577; interval +0.0312 to +0.0827) and
validation (+0.0627; +0.0266 to +0.1025). Approximate Benjamini–Hochberg q is
0.0025 across these five validation candidates. This is a retrospective,
selection-aware descriptive screen, not confirmatory evidence: the same
history and source universe have been used elsewhere in Crymon. Its plausible
use is future risk-budget or stop-distance research. It has no signed return
prediction and has not been tested in a portfolio overlay.

## Implementation and limitations

`src/research_new_factor_families.py` rebuilds the exact factors, daily
cross-sectional Rank IC, top-minus-bottom quintile spread, 14-calendar-day
block intervals, Newey–West t-statistics, and 10/30 bps partially adjusted
market-neutral portfolios. The [complete table](results/new_factor_families.csv)
and [protocol](results/new_factor_families_protocol.json) retain both splits.

Costs omit funding, borrow and market impact. The fixed surviving histories
are not a delisting-complete point-in-time universe. Five tests were adjusted
within this finite screen only; the adjustment does not cover earlier Crymon
experiments or all researcher choices. The conclusion is to retain the
volatility ratio as a risk-monitoring hypothesis, reject the directional
candidates, and require a genuinely prospective sample before any claim of
predictive utility.

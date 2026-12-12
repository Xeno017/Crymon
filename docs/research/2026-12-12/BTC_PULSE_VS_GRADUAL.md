# BTC one-minute pulse vs gradual shock: no matched evidence

The fixed BTCUSDT spot test covered January–June 2025 and January–June 2026.
Neither window was used by the predecessor 2021–2023 or 2025 H2 BTC shock
studies; 2026 market history overlaps a consumed project derivatives
holdout, and broader exposure to 2025 H1 is not established. Neither is
prospective or claimed untouched.

All 12 [official Binance spot archives](https://github.com/binance/binance-public-data)
passed published SHA-256, ZIP CRC and 1m clock checks: 521,280/521,280 valid
positive-activity bars, and 52,097/52,097 full clocks in **each** half-year
(100%, above the locked 99.5% threshold). There were no missing, malformed,
or nonstandard-close bars. Full gate receipt was pinned before comparing
outcomes.

Five signed minute contributions partitioned the identical v1 shock;
pulse meant at least 70% from one minute, gradual meant no more than 40%
from one minute and at least four minutes in the break direction. Events
used a 70m cooldown across all arms and directions; the 30m price proxy
used a one-minute post-shock entry delay. Half-years and directions were
reported separately without pooling.

| Test window / break | Calm pulse n | Calm gradual n | Earlier calendar, magnitude and breakout matched pairs |
|---|---:|---:|---:|
| 2025 H1 down | 1 | 1 | 0 |
| 2025 H1 up | 0 | 0 | 0 |
| 2026 H1 down | 1 | 4 | 0 |
| 2026 H1 up | 1 | 2 | 0 |

The experiment therefore does not estimate pulse-versus-gradual
incremental returns: all four cells failed the predeclared minimum of
30 pairs. For context, the very small unmatched down-pulse means under
10/30bp per side were −40.60/−80.56 bps in 2025 H1 and +66.39/+26.22 bps
in 2026 H1, one observation each. The 2026 H1 up-pulse price diagnostic
was −35.82/−75.85 bps, also one observation; it was not an executable
spot short. Same-shape ordinary-control diagnostics produced only two
pairs in total, both gradual and both in 2026 H1. Neither those nor the
unmatched observations justify a trade, a claim of no mechanism, or
relaxing the thresholds on these histories.

A next test should freeze an independent observable, such as quote
replenishment with verified historical or prospective order-book receipts,
or plan more new dates for the same test before any outcome is viewed.
No orders, live data claims, or execution validation.

Five offline synthetic checks passed (`python -m unittest -v test_experiment`).
`LOCK.md`, `DESIGN.sha256`, and `EXECUTION.sha256` record pre-outcome
choices; `PIN.json` records coverage and source identity, `RESULT.json`,
`events.csv` and `pairs.csv` carry the results. The implementation refuses
to overwrite a frozen result. This folder is a local research artifact.

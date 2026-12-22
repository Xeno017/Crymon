# Binance USDT perpetual hourly archive coverage

As of 2026-12-10, Crymon has inventoried the Binance public monthly USDⓈ-M `USDT` 1h kline archive for 2023-01 through 2026-11. The local directory contains 20,338 ZIP files across 919 distinct contract names. Every requested file matched its official `.CHECKSUM` SHA-256, passed ZIP CRC, and matched the inventory byte size. Every CSV also passed the content audit for timestamp order, hourly alignment, month ownership, finite positive OHLC, and nonnegative volume. See `outputs/binance_usdt_2023_2026_protocol.json`, `outputs/historical_prices_binance_usdt_2023_2026_protocol.json`, and `outputs/historical_prices_binance_usdt_2023_2026_content_protocol.json` for the machine-readable checks.

The compact annual summary is `docs/results/usdt_archive_coverage_2023_2026.csv`, also visible in Market & Universe Explorer. The full local content manifest is `outputs/historical_prices_binance_usdt_2023_2026_content.csv`.

| Year | Archive names | Names with positive turnover | Hourly rows | Zero-turnover rows |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 253 | 246 | 1,740,046 | 76,051 |
| 2024 | 384 | 374 | 2,583,636 | 154,318 |
| 2025 | 611 | 586 | 4,278,367 | 394,199 |
| 2026 Jan–Nov | 905 | 835 | 5,967,179 | 897,752 |

Across the entire period, 913 names have at least one positive-turnover bar. Six archived names have none. There are 1,522,320 zero-turnover rows and 2,006 entirely zero-turnover month archives. There are ten internal gaps longer than one hour across all files. These records are retained as source evidence, but zero-turnover bars must not be treated as executable prices or used to fill a trading universe. Yearly name counts are distinct within each year and are not additive.

This is **source coverage**, not a point-in-time investable universe. Listing and delisting announcement times, contract renames, funding and mark coverage, and executable exits still require separate checks. In particular, an archive month may include stale post-trading rows. The archive itself does not establish that a token was available on DEX or spot before its futures listing. New factor claims must use time-specific eligibility and an untouched holdout after these checks.

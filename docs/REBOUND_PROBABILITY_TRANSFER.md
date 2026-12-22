# Does a simple probability model rescue the rebound event?

**Decision: no.** This is a retrospective, post-screen diagnostic on the
previously disclosed 2024–2026 rebound events. It is not an untouched holdout.

The event rule and five-nearest same-coin/month controls remain those in the
[altcoin rebound study](ALTCOIN_REBOUND_STUDY.md). For uptrend dips with a
matched control, the label is a **greater than 3%** futures price return from
next-hour open to 24 hours later, before fees, funding and impact. We fit one
fixed-penalty logistic model to 755 fixed-50 events in 2024. Inputs: shock size,
log volume multiple, shock-hour close location, low sweep/reclaim, prior 30-day
run-up, 24-hour BTC-relative strength and prior BTC return. Clipping,
imputation and scaling are fit on 2024 only. A constant 2024 event rate is the
probability baseline; no threshold or penalty search is performed.

| Cohort | Year | Events | AUC | Model Brier | Constant Brier | Top-score 20% matched excess |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 50, training | 2024 | 755 | 0.659 | 0.197 | 0.219 | +5.87 pp |
| Fixed 50 | 2025 | 621 | 0.408 | 0.195 | 0.186 | -2.67 pp |
| Fixed 50 | 2026 Jan–Nov | 658 | 0.494 | 0.170 | 0.163 | -2.40 pp |
| Outside 26 | 2024 | 169 | 0.667 | 0.200 | 0.201 | +2.56 pp |
| Outside 26 | 2025 | 344 | 0.462 | 0.212 | 0.200 | +0.72 pp |
| Outside 26 | 2026 Jan–Nov | 373 | 0.408 | 0.210 | 0.187 | -0.87 pp |

The apparent 2024 training gain reverses or vanishes in later years; model
probabilities are **worse than the constant training-rate baseline** in Brier
and log loss for both later fixed-50 years and both later outside-26 years.
This rules out promoting this seven-feature combination as a rebound model.
The drop in positive-event frequency from 32.3% in 2024 to 23.0% and 16.6%
in the fixed-50 later years also makes a fixed probability threshold unstable.
The 26-coin set was chosen retrospectively and is not an unbiased external
population. Top-20% returns are descriptive, without cost, block interval or
trade-capacity assessment; a nominal positive 2025 outside-26 cell is not a
validated strategy.

[Complete results](results/rebound_probability_transfer.csv) ·
[Protocol](results/rebound_probability_protocol.json) ·
[Reproducible script](../src/research_rebound_probability.py).

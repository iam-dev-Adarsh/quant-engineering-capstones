# A price pipeline with no look-ahead

Provenance: 22 tickers, 2015-01-02 to 2026-12-08, cut seed 20240617.
Pipeline (panel, signals, backtest, audit) on cached files: under 1 s (budget met). The 20-cut truncation test runs separately and is a test, not part of the pipeline.

## 1. Panel

- Tickers: 22 (20 US, 2 LSE: BP.L, HSBA.L); DEXUSUK supplies USD per pound.
- Dates: 2015-01-02 to 2026-12-08 (3,002 rows, the union of both calendars).
- Forward-filled cells: 196, longest gap 2 days, limit 3.

The two markets keep different holidays, so the joined calendar has dates
where only one side traded. The LSE tickers needed the most fills:

| Ticker | Filled | Longest gap | Still missing |
|---|---:|---:|---:|
| BP.L | 88 | 2 | 0 |
| HSBA.L | 88 | 2 | 0 |
| AMZN | 1 | 1 | 0 |
| BA | 1 | 1 | 0 |
| CAT | 1 | 1 | 0 |

Returns are computed per ticker on its own trading days, before any
alignment, so a filled cell can never become a flat return.

## 2. Every daily move over 40%

The delivered close field is already back-adjusted through every split,
so an audit on it finds zero moves over 40%. Reconstructing as-traded
prices from the split factors restores them:

| Date | Ticker | Move | Kind | Evidence |
|---|---|---:|---|---|
| 2020-08-31 | AAPL | -74.15% | split | 4-for-1 split; adjusted series shows +3.39% on the day |
| 2021-07-20 | NVDA | -75.22% | split | 4-for-1 split; adjusted series shows -0.89% on the day |
| 2022-06-06 | AMZN | -94.90% | split | 20-for-1 split; adjusted series shows +1.99% on the day |
| 2022-07-18 | GOOGL | -95.12% | split | 20-for-1 split; adjusted series shows -2.46% on the day |
| 2024-02-26 | WMT | -66.05% | split | 3-for-1 split; adjusted series shows +1.85% on the day |
| 2024-06-10 | NVDA | -89.93% | split | 10-for-1 split; adjusted series shows +0.75% on the day |

6 moves, all explained by corporate actions on the same date,
with no data errors and no unexplained price events. The three fractional
splits (PFE 1.054, IBM 1.046, MMM 1.196) do not appear because the largest
is -16.4%, below the threshold.

## 3. Long-short momentum backtest

Each month, rank on the trailing 12-month return skipping the latest month,
hold the top 5 long and the bottom 5 short in equal
weights, gross exposure 1.0, net exposure 0.0, and shift the book one month
before it earns anything.

| Measure | Value |
|---|---:|
| Months traded | 144 |
| Annualised return | +1.92% |
| Annualised volatility | 10.69% |
| Sharpe (no risk-free rate) | 0.180 |
| Cumulative growth | 1.257x |
| Worst month | -10.43% |
| Share of winning months | 51.4% |

## 4. Does the pipeline look ahead?

Two different faults, caught by two different tests. Neither notices the
other, and merging them would hide that.

| Fault | Test | Result |
|---|---|---|
| A signal that reads later data | Truncation, 20 cuts (seed 20240617) | passed |
| A correct signal traded in its own month | Execution-timing check | 0 violations |

The truncation test rebuilds every signal from data cut at a random date and
requires every value up to that date to be unchanged. It fails on momentum
computed from a forward return, which the suite verifies directly.

It does not fail when the execution shift is deleted, because deleting the
shift changes no value dated at or before the cut: it only drops the forward
return. That is a timing fault rather than a look-ahead, and the timing check
is what catches it, reporting 120 same-month books when the shift is removed.

## 5. What this does not show

- No transaction costs, borrow fees or market impact. A monthly turnover
  long-short book would pay materially for all three.
- A Sharpe below 1 over monthly data is not evidence of an edge. It is
  evidence of a plausible signal that needs costs modelled first.
- The two LSE stocks add a currency dimension, not a cross-listing study.

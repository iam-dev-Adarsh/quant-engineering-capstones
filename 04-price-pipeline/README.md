# A price pipeline with no look-ahead

Raw daily prices become one clean panel, a monthly momentum signal and a
long-short backtest, with tests that fail when the pipeline peeks at data it
could not have had.

Part of the [quant-engineering capstone](../README.md) collection and built to
the [capstone standard](../CONCEPT.md).

## Results at a glance

Sample: 22 tickers (20 NYSE/Nasdaq, 2 LSE), 2015-01-02 to 2026-12-08,
3,002 rows on the union of both calendars, plus FRED DEXUSUK for the
pound-dollar rate. Every number is from
[`artifacts/results.md`](./artifacts/results.md).

- The truncation test passes at **20 of 20** cut dates, comparing up to 7,920
  cells per cut, and **fails** on a signal built from a forward return.
- The pipeline runs in **under 0.1 s** on cached files; the 20-cut test runs
  separately and is not part of that budget.
- All **6** daily moves over 40% are splits. An audit on the delivered price
  field would have found **zero**, because Yahoo already back-adjusts it.
- The strategy grows 1.26x over 144 months with a Sharpe of 0.18 and a -33%
  drawdown, which is not an edge worth claiming.

![Long-short equity and drawdown](./artifacts/equity_curve.png)

## The one thing this project is about

A backtest leaks when it uses information it could not have had. That happens
in two different ways, and they need two different tests:

| Fault | What it looks like | Caught by |
|---|---|---|
| A signal reads later data | Momentum built from next month return | Truncation test |
| A correct signal traded instantly | Book set and traded at the same close | Execution-timing check |

**The truncation test cannot catch the second one.** Deleting the execution
shift changes no value dated at or before the cut; it only drops the forward
return. A test that claimed to catch both would be claiming something false, so
this project splits them and says so in the report.

Measured:

- With the shift, the timing check reports **0 violations**: every book is
  decided from month ends strictly earlier than the month it trades.
- Without the shift, it reports **120 violations**, one for nearly every month.
- With a forward-looking momentum, truncation **fails** at the first cut.

## The calendar problem

The LSE and NYSE keep different holidays, so joining on date leaves days where
only one market traded. Forward-filling up to three days is correct for
**prices** and poisonous for **returns**: a stale cell repeated across a gap
turns a multi-day move into a one-day move attributed to the wrong day.

So returns are computed per ticker on that ticker own trading days, before any
alignment. The evidence this works:

| Ticker | Filled cells | Longest gap | Zero returns on filled days |
|---|---:|---:|---:|
| BP.L | 88 | 2 | 0 of 55 |
| HSBA.L | 88 | 2 | 0 of 55 |
| Any US stock | 1 | 1 | not applicable |

Had returns been computed after filling, every one of those 55 dates would
have produced a fake flat return.

## Currency

LSE prices arrive in pence (`GBp`) and DEXUSUK is USD per pound, so the
conversion is `pence / 100 * rate`. BP.L comes out near **$6.30** in 2015, which
is right. Skipping the division by 100 would put it near $630 and it would
dominate every cross-sectional rank. A test asserts the conversion against an
independently computed value on a known date.

## Every move over 40%

The delivered `close` field is **already split-adjusted**, so nothing in it
moves more than 40%. Reconstructing as-traded prices as `close * factor` before
each split restores them:

| Date | Ticker | As traded | Kind |
|---|---|---:|---|
| 2020-08-31 | AAPL | -74.15% | 4-for-1 split |
| 2021-07-20 | NVDA | -75.22% | 4-for-1 split |
| 2022-06-06 | AMZN | -94.90% | 20-for-1 split |
| 2022-07-18 | GOOGL | -95.12% | 20-for-1 split |
| 2024-02-26 | WMT | -66.05% | 3-for-1 split |
| 2024-06-10 | NVDA | -89.93% | 10-for-1 split |

Six moves, all corporate actions, no data errors, no unexplained price events.
The three fractional splits (PFE 1.054, IBM 1.046, MMM 1.196) do not appear
because the largest is -16.4%.

## The backtest

Rank on trailing 12-month return skipping the latest month, hold the top 5 long
and bottom 5 short at equal weight, gross exposure 1.0, net exposure exactly
zero, and shift the book one month.

| Measure | Value |
|---|---:|
| Months traded | 144 |
| Annualised return | +1.92% |
| Annualised volatility | 10.69% |
| Sharpe, no risk-free rate | 0.180 |
| Cumulative growth | 1.257x |
| Worst month | -10.43% |
| Winning months | 51.4% |

These are **not** good numbers, and that is the point of reporting them. A
Sharpe of 0.18 before costs is not an edge, and the curve spends its last four
years falling.

## Running it

```
python -m pip install -e ".[dev]"
python -m pipeline.report               # write both artifacts
python -m pipeline.report --check       # verify they match a fresh run
python -m pipeline.report --refresh-data  # re-download prices and FX
python -m pytest -q
```

Prices and the FX rate are pinned in `data/`, so a clone reproduces the
published numbers offline. `--refresh-data` is the only path that touches the
network.

## Layout

```
src/pipeline/
  data.py         download, pin and load the raw tables
  panel.py        calendar join, currency conversion, bounded forward-fill
  audit.py        reconstruct as-traded prices and explain large moves
  signals.py      returns, volatility, month-end returns, momentum
  backtest.py     vectorised long-short with the execution lag inside
  align.py        execution-timing check that catches a deleted shift
  truncation.py   20-cut truncation test and its leaky control
  report.py       artifacts and the --check gate
tests/test_pipeline.py   16 tests across panel, signals, backtest, timing
docs/ENGINEERING.md      defects found while building, and how
```

## What this does not show

- **No costs.** No commission, borrow fee or impact. Monthly turnover on a
  20-name long-short book would eat most of a 1.92% annual return.
- **One sample.** Nine years, one universe of large cap names, one regime shift.
- **No cross-sectional neutrality.** The book is dollar neutral but not beta or
  sector neutral, so much of the volatility is unintended factor exposure.

## References

- Jegadeesh, N. and Titman, S. (1993). Returns to buying winners and selling
  losers. *Journal of Finance*.
- Lo, A. and MacKinlay, A. (1988). Stock market prices do not follow random walks.
- `pandas` documentation on `pct_change`, `rolling` and `ffill`.

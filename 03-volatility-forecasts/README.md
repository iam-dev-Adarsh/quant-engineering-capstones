# Forecasting tomorrow's volatility

EWMA and GARCH(1,1) forecasts of S&P 500 variance, scored walk-forward against
a 20-day rolling window on five years the models never saw.

Part of the [quant-engineering capstone](../README.md) collection and built to the
[capstone standard](../CONCEPT.md).

## Results at a glance

Sample: 4,764 `SPY` daily closes, 2008-01-02 to 2026-12-08 (18.9 years), giving
4,763 log returns. Test window: the last five years, 2021-12-08 to 2026-12-08,
1,255 trading days. GARCH(1,1) refitted on the first trading day of each month,
61 refits. Every number below is copied from
[`artifacts/results.md`](./artifacts/results.md).

- The three diagnostics tell the textbook story: returns show **weak** serial
  correlation, their squares show **strong** serial correlation, and excess
  kurtosis is **14.0** against 3.0 for a normal distribution.
- Both volatility models beat the 20-day baseline, but **by a few percent, not
  by the orders of magnitude the folklore implies**: best QLIKE is EWMA at
  **1.54646** (+3.72% skill), best MSE is GARCH at **1.3571e-07** (+5.40%).
- The two loss functions **disagree about the winner**, for a structural reason
  rather than a bug, and the report explains which to prefer and why.
- Variance ratios are 0.90, 0.82 and 0.76 at 2, 5 and 10 days. All point at mean
  reversion and **none is significant**, so a random walk cannot be rejected.

![Forecast volatility against the squared-return proxy](./artifacts/volatility_forecasts.png)

## The question

Daily returns are close to unpredictable. Their *magnitude* is not: quiet weeks
cluster with quiet weeks and violent days cluster with violent days. A model that
exploits that clustering should forecast tomorrow's variance better than a simple
average of the recent past.

This project measures how much better, out of sample, and refuses to report the
answer without also reporting how noisy that measurement is.

## Walk-forward scoreboard

| Forecast | QLIKE | MSE | QLIKE skill | MSE skill |
|---|---:|---:|---:|---:|
| 20-day rolling (baseline) | 1.60618 | 1.4345e-07 | - | - |
| EWMA, lambda = 0.94 | **1.54646** | 1.3650e-07 | **+3.72%** | +4.85% |
| GARCH(1,1), monthly refit | 1.54938 | **1.3571e-07** | +3.54% | **+5.40%** |

Skill is `1 - loss / baseline loss`. The target is each day's squared return, and
every forecast uses only earlier days, which `tests/test_no_lookahead.py` enforces.

### Why the two losses disagree

MSE is minimised by getting the typical day right and is dominated by a handful of
large returns, so it rewards a model that tracks the level of volatility. QLIKE is
scale-free and penalises under-forecasting a spike far more than over-forecasting a
quiet day, so it rewards a model that reacts quickly. GARCH edges ahead on the first
and EWMA on the second.

Reporting one number would hide that choice. For risk purposes the QLIKE ordering
is the more defensible one, because understating volatility is the expensive
error.

## Two days the target cannot score

2 of the 1,255 test days had an **exactly zero** return, where QLIKE is infinite.
They are excluded from QLIKE and kept for MSE, and the count is printed in the
report. Clipping the ratio to an arbitrary floor would have hidden the fact that
the two loss columns are computed on slightly different samples.

## Reading the stylised facts

| Test | Series | Statistic | Reading |
|---|---|---:|---|
| Ljung-Box, 20 lags | returns | 131.99 | autocorrelated, but weakly |
| Ljung-Box, 20 lags | squared returns | 5620.10 | strongly autocorrelated |
| ADF | prices | 1.638 | unit root, as expected |
| ADF | returns | -76.420 | stationary |
| Excess kurtosis | returns | 14.01 | far from normal |

The squared-return statistic is 43 times the level statistic. That gap is the
premise of the whole project: the returns themselves are barely predictable, while
their variance is very predictable.

## Running it

```
python -m pip install -e .
python -m volforecast.report            # regenerate the artifacts
python -m volforecast.report --check    # verify artifacts match a fresh run
python -m pytest -q
```

The report takes about a minute on a laptop, almost all of it in the 61 GARCH
fits. `--refresh-data` re-downloads prices; the pipeline otherwise reads the pinned
cache in `data/spy.parquet` so published numbers reproduce exactly.

## Layout

```
src/volforecast/
  data.py          download, pin, and derive log returns
  diagnostics.py   Ljung-Box, kurtosis, ADF, variance ratios
  forecasters.py   rolling baseline, EWMA, GARCH(1,1)
  scoring.py       QLIKE, MSE, skill scores, walk-forward assembly
  report.py        artifacts and the --check gate
tests/
  test_no_lookahead.py   the leakage test, plus its own negative control
  test_diagnostics.py    known-truth checks for every statistical routine
docs/
  DERIVATIONS.md   the formulas, derived rather than cited
  ENGINEERING.md   defects found while building, and how they were fixed
```

## What would change the conclusion

- **A realised-variance target.** Squared daily return is a very noisy proxy for
  variance, which caps how much any model can look better. Scoring against 5-day
  realised variance would separate the models more sharply. It is a different
  study with a different target, so it is not bolted on here.
- **Confidence intervals on the skill scores.** The 3-4% gaps are small enough that
  a block bootstrap over test days could plausibly straddle zero. The ranking
  should be read as suggestive, not settled.
- **A longer test window.** Five years is one calm-regime-plus-two-shocks sample.

## References

- Lo, A. and MacKinlay, A. (1988). Stock market prices do not follow random walks.
- Patton, A. (2011). Volatility forecast comparison using imperfect volatility
  proxies. *Journal of Econometrics*.
- Hansen, P. and Lunde, A. (2005). A forecast comparison of volatility models.
- Sheppard, K. et al. The `arch` package documentation.

# 02 - Market betas for ten real stocks

A regression table for ten large US stocks: each stock's beta and alpha on the
Fama-French factors, the uncertainty on both, and a test of whether the extra
size and value factors actually earn their place out of sample.

Part of the [quant engineering capstone archive](../README.md), built to the
[capstone standard](../CONCEPT.md).

## Results at a glance

Sample: 249 months, 2006-02 to 2026-10. Bootstrap: 10,000 wild-bootstrap draws
per stock, master seed `20060131`. Rolling evaluation: 120-month training
windows stepped 6 months, each holding out the next 24. Coverage study: 1,000
replications at 1,000 bootstrap draws, seed `31415`. Every number below is
copied from [`artifacts/results.md`](./artifacts/results.md).

- NumPy betas match statsmodels to **1.2e-15**, ten orders of magnitude inside
  the six-decimal acceptance criterion.
- Betas span **0.374** (WMT) to **1.136** (AAPL), a threefold spread in
  market sensitivity across supposedly similar large caps.
- **Only AAPL's alpha survives** the Bonferroni correction: raw p = 0.0037,
  adjusted 0.0367. MCD (0.0222 to 0.2221) and WMT (0.0317 to 0.3172) both
  cross 5% once multiplicity is charged.
- Adding size and value raises in-sample R-squared for **10 of 10** stocks.
  On a single 24-month holdout it raises out-of-sample R-squared for only
  **4 of 10**; over 18 overlapping windows it raises the mean out-of-sample
  score for **8 of 10**. The single-window answer is a draw from a wide
  distribution, and the spread between those two numbers is the most useful
  result in the study.
- Classical standard errors understate beta uncertainty by up to **32%**. The
  alpha tests are therefore slightly optimistic, which strengthens rather than
  weakens the Bonferroni conclusion.
- Every interval method is **simulated against a known true beta**. Under
  normal errors coverage is 95.0%; under heavier Student-t tails all three
  undercover slightly, the bootstrap most (92.6%).

## Acceptance criteria

| Criterion | Result |
|---|---|
| Table with beta, both intervals, alpha p-value before and after Bonferroni | [`artifacts/results.md`](./artifacts/results.md) |
| Out-of-sample R-squared for one and three factors | Same file, third and fourth tables |
| NumPy betas match statsmodels to six decimals | Worst gap **1.2e-15**; enforced in `tests/test_parity.py` |
| Gate command exits zero | `python -m market_betas.report --check` |

## Beta and intervals

| Ticker | Beta | SE | 95% t interval | 95% bootstrap interval |
|---|---:|---:|---|---|
| AAPL | 1.1355 | 0.0995 | [0.940, 1.331] | [0.910, 1.356] |
| CSCO | 1.0680 | 0.0821 | [0.906, 1.230] | [0.898, 1.238] |
| MSFT | 0.9450 | 0.0768 | [0.794, 1.096] | [0.817, 1.077] |
| MMM | 0.9025 | 0.0693 | [0.766, 1.039] | [0.767, 1.040] |
| IBM | 0.7969 | 0.0823 | [0.635, 0.959] | [0.614, 0.970] |
| KO | 0.4557 | 0.0584 | [0.341, 0.571] | [0.315, 0.596] |
| MCD | 0.4554 | 0.0594 | [0.338, 0.572] | [0.318, 0.594] |
| PEP | 0.4486 | 0.0557 | [0.339, 0.558] | [0.312, 0.581] |
| PG | 0.4037 | 0.0606 | [0.284, 0.523] | [0.280, 0.527] |
| WMT | 0.3740 | 0.0702 | [0.236, 0.512] | [0.221, 0.526] |

The bootstrap interval is wider than the t interval for eight of the ten stocks,
by as much as 22.8% (PEP) and narrower for two (MSFT by 14.0%, MMM by 0.1%). The
gap is not a clean function of beta: it tracks residual tail weight, which the
classical interval assumes away and the resampling interval inherits. Both are
reported because neither dominates on this evidence.

![Beta intervals](./artifacts/beta_intervals.png)

## Alpha and multiplicity

| Ticker | Alpha (monthly) | t | p | Bonferroni p | Survives |
|---|---:|---:|---:|---:|---|
| AAPL | +1.329% | +2.93 | 0.0037 | **0.0367** | **yes** |
| MCD | +0.622% | +2.30 | 0.0222 | 0.2221 | no |
| WMT | +0.691% | +2.16 | 0.0317 | 0.3172 | no |
| MSFT | +0.631% | +1.80 | 0.0729 | 0.7286 | no |
| KO | +0.449% | +1.69 | 0.0925 | 0.9253 | no |
| PG | +0.269% | +0.98 | 0.3300 | 1.0000 | no |
| PEP | +0.179% | +0.71 | 0.4802 | 1.0000 | no |
| IBM | +0.167% | +0.45 | 0.6564 | 1.0000 | no |
| CSCO | +0.122% | +0.33 | 0.7443 | 1.0000 | no |
| MMM | -0.028% | -0.09 | 0.9303 | 1.0000 | no |

Three stocks look significant before correction and one after. That gap is the
point of the exercise: at a nominal 5% across ten tests, roughly half a false
positive is expected even when no stock has any alpha at all.

## One factor against three, out of sample

| Ticker | R2 (1) | R2 (3) | OOS R2 (1) | OOS R2 (3) | OOS change |
|---|---:|---:|---:|---:|---:|
| AAPL | 0.3625 | 0.4295 | -0.0240 | -0.2016 | -0.178 |
| MSFT | 0.4144 | 0.4894 | 0.2022 | 0.3389 | +0.137 |
| CSCO | 0.4109 | 0.4128 | 0.3304 | 0.3422 | +0.012 |
| KO | 0.2465 | 0.3783 | -0.2799 | -0.2082 | +0.072 |
| MCD | 0.2629 | 0.3255 | -0.4249 | -0.4866 | -0.062 |
| MMM | 0.4396 | 0.4660 | 0.1009 | 0.1668 | +0.066 |
| IBM | 0.3334 | 0.3471 | 0.1269 | 0.1268 | -0.000 |
| PG | 0.1692 | 0.2947 | 0.0375 | -0.1029 | -0.140 |
| PEP | 0.2590 | 0.3374 | -0.1120 | -0.2229 | -0.111 |
| WMT | 0.1169 | 0.1827 | 0.0276 | -0.0900 | -0.118 |

The three-factor model wins in sample for all ten stocks and, on this window,
in out-of-sample terms for four. Sixteen of the twenty out-of-sample scores are
below the period's mean, and six are negative: on this window the factor model
does worse than simply predicting the average return of the test months.

That is one window. Asking the same question over every window tells a
different story.

The single 24-month holdout is a sample of size one. Repeating the comparison
over 18 overlapping splits, each training on 120 months and holding out the
next 24, shows the three-factor model ahead on average for eight of the ten
stocks.

| Ticker | Windows | Mean OOS gain | Share positive | Worst | Best |
|---|---:|---:|---:|---:|---:|
| AAPL | 18 | +0.0447 | 72% | -0.155 | +0.256 |
| MSFT | 18 | +0.1213 | 78% | -0.143 | +0.357 |
| CSCO | 18 | -0.0163 | 28% | -0.078 | +0.054 |
| KO | 18 | +0.1139 | 89% | -0.012 | +0.241 |
| MCD | 18 | +0.0362 | 67% | -0.157 | +0.165 |
| MMM | 18 | +0.0137 | 56% | -0.037 | +0.094 |
| IBM | 18 | +0.0300 | 67% | -0.066 | +0.160 |
| PG | 18 | +0.1042 | 78% | -0.191 | +0.317 |
| PEP | 18 | -0.0224 | 67% | -0.497 | +0.147 |
| WMT | 18 | +0.0767 | 78% | -0.070 | +0.203 |

CSCO and PEP are behind on average, and CSCO is the clearest case against the
bigger model. PEP is the instructive one: it wins in 67% of windows yet loses
on average, because its worst window is catastrophic relative to its gains. A
mean and a win rate disagreeing is normal, and reporting one without the other
would be a choice about which story to tell.

![Residual diagnostics](./artifacts/residual_diagnostics.png)

## Run it

Python 3.10 or newer. Roughly a minute on a laptop, most of it in the
bootstrap.

```bash
cd 02-market-betas
python -m pip install -e ".[dev]"
python -m pytest -q
python -m market_betas.report --check
```

`--draws` sets bootstrap replications and `--seed` the master seed. The report
downloads both inputs at run time and writes the three files in `artifacts/`.

## Layout

```text
02-market-betas/
  src/market_betas/
    data.py         download and parse French factors and Yahoo prices
    regression.py   OLS, standard errors, intervals, wild bootstrap
    analysis.py     beta intervals, Bonferroni, out-of-sample comparison
    report.py       the table, both charts, and the --check gate
  tests/test_parity.py   NumPy against statsmodels, plus data-loading checks
  docs/DERIVATIONS.md    the algebra behind every reported statistic
  docs/ENGINEERING.md    traps, fixes, and verification evidence
```

## Data

- **Factors:** Kenneth French's `F-F_Research_Data_Factors_CSV.zip`, downloaded
  at run time. The live file ends at 2026-10.
- **Prices:** Yahoo Finance monthly adjusted closes, pinned in
  `data/prices.parquet` after a single download and read from there on every
  run. `adjclose` is already back-adjusted for splits and dividends.
- **Universe:** five NYSE (KO, MCD, MMM, IBM, PG, PEP, WMT) and three Nasdaq
  (AAPL, MSFT, CSCO) names. The list is fixed in `data.TICKERS`.

Pass `--refresh-data` to re-download prices and rewrite the pin. The factor
file is still fetched live on each run; it was byte-identical across repeated
downloads, while Yahoo's adjusted closes moved in the sixth decimal, which is
why only prices are pinned. Measurements are in
[`docs/ENGINEERING.md`](./docs/ENGINEERING.md) section 12.

## Conventions and limits

- **Window:** the intersection of the price history and the factor file, both
  ends. The first price month cannot produce a return, so the sample starts in
  2006-02.
- **Returns:** simple monthly returns from adjusted closes, excess over the
  one-month Treasury bill (`RF`). Not log returns; the regression is in excess
  simple returns, which is the convention the factor files are built for.
- **Alpha** is the monthly intercept, reported in percent per month.
- **Bonferroni** controls the family-wise error rate at 5% across ten tests.
  It is conservative here because the alphas are correlated; the survivor
  count is a lower bound, not an estimate.
- **Out-of-sample R2** is measured against the held-out window's own mean and
  is therefore unbounded below. A negative value means the model lost to that
  baseline.
- Two factors on one 24-month holdout is a small test. The direction of the
  result is the finding; the exact numbers would move under a different split.
- This is a description of past returns, not a forecast and not a trading
  strategy.

## License

MIT. See [LICENSE](./LICENSE).

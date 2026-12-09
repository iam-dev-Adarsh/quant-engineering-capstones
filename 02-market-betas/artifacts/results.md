# Measured results

Sample: 249 monthly observations from 2006-02 to 2026-10.
Bootstrap draws: 10,000 per stock. Master seed: `20060131`.

## Beta and both intervals

| Ticker | Beta | SE | 95% t interval | 95% bootstrap interval | Pct in interval |
|---|---:|---:|---|---|---:|
| AAPL | 1.1355 | 0.0995 | [0.940, 1.331] | [0.910, 1.356] | 91.6% |
| MSFT | 0.9450 | 0.0768 | [0.794, 1.096] | [0.817, 1.077] | 97.7% |
| CSCO | 1.0680 | 0.0821 | [0.906, 1.230] | [0.898, 1.238] | 93.6% |
| KO | 0.4557 | 0.0584 | [0.341, 0.571] | [0.315, 0.596] | 88.3% |
| MCD | 0.4554 | 0.0594 | [0.338, 0.572] | [0.318, 0.594] | 90.2% |
| MMM | 0.9025 | 0.0693 | [0.766, 1.039] | [0.767, 1.040] | 95.0% |
| IBM | 0.7969 | 0.0823 | [0.635, 0.959] | [0.614, 0.970] | 92.5% |
| PG | 0.4037 | 0.0606 | [0.284, 0.523] | [0.280, 0.527] | 94.0% |
| PEP | 0.4486 | 0.0557 | [0.339, 0.558] | [0.312, 0.581] | 88.3% |
| WMT | 0.3740 | 0.0702 | [0.236, 0.512] | [0.221, 0.526] | 92.2% |

## Alpha, before and after the Bonferroni correction

| Ticker | Alpha (monthly) | Alpha SE | t | p | Bonferroni p | Survives at 5% |
|---|---:|---:|---:|---:|---:|---|
| AAPL | +1.329% | 0.453% | +2.93 | 0.0037 | 0.0367 | yes |
| MCD | +0.622% | 0.270% | +2.30 | 0.0222 | 0.2221 | no |
| WMT | +0.691% | 0.320% | +2.16 | 0.0317 | 0.3172 | no |
| MSFT | +0.631% | 0.350% | +1.80 | 0.0729 | 0.7286 | no |
| KO | +0.449% | 0.266% | +1.69 | 0.0925 | 0.9253 | no |
| PG | +0.269% | 0.276% | +0.98 | 0.3300 | 1.0000 | no |
| PEP | +0.179% | 0.254% | +0.71 | 0.4802 | 1.0000 | no |
| IBM | +0.167% | 0.375% | +0.45 | 0.6564 | 1.0000 | no |
| CSCO | +0.122% | 0.374% | +0.33 | 0.7443 | 1.0000 | no |
| MMM | -0.028% | 0.316% | -0.09 | 0.9303 | 1.0000 | no |

At a family-wise level of 5% across the ten tests, **1** alpha survives: AAPL.

## One factor against three, out of sample
## One factor against three, out of sample

A single split is reported first because it is the weaker evidence, and it is included to show how easily one window misleads. Both models are fitted on the first 225 months and scored on the last 24. Out-of-sample R2 is measured against the test window's own mean.

| Ticker | R2 (1 factor) | R2 (3 factors) | OOS R2 (1) | OOS R2 (3) | OOS change |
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

On this one split, adding size and value raises in-sample R2 for **10/10** stocks but out-of-sample R2 for only **4/10**.

## The same question over every window

The single split above lands in one place. This section repeats it over every 120-month training window stepped 6 months at a time, holding out the following 24 months. Windows overlap, so the results are not independent and no p-value is attached; the positive share describes stability rather than significance.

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

Over these windows **8/10** stocks show a positive mean out-of-sample gain from the three-factor model, against **4/10** on the single split. The two numbers disagree because one is a draw from a wide distribution and the other averages over it. The single-split figure is therefore not evidence that the extra factors fail out of sample; it is evidence that a single window is a poor way to ask.

## Beta under robust covariance

The classical standard error assumes the residual variance is the same every month. Volatility clusters, so the assumption is false here. HC1 and HC3 let each observation carry its own variance; HAC also allows serial correlation. Reported betas are unchanged, since only the standard errors move.

| Ticker | Beta | Classical SE | HC1 SE | HC3 SE | HAC SE | Max ratio |
|---|---:|---:|---:|---:|---:|---:|
| AAPL | 1.1355 | 0.0995 | 0.1128 | 0.1155 | 0.1006 | 1.16 |
| MSFT | 0.9450 | 0.0768 | 0.0669 | 0.0679 | 0.0669 | 0.88 |
| CSCO | 1.0680 | 0.0821 | 0.0877 | 0.0892 | 0.0856 | 1.09 |
| KO | 0.4557 | 0.0584 | 0.0727 | 0.0749 | 0.0620 | 1.28 |
| MCD | 0.4554 | 0.0594 | 0.0705 | 0.0717 | 0.0778 | 1.31 |
| MMM | 0.9025 | 0.0693 | 0.0705 | 0.0724 | 0.0813 | 1.17 |
| IBM | 0.7969 | 0.0823 | 0.0929 | 0.0945 | 0.0976 | 1.19 |
| PG | 0.4037 | 0.0606 | 0.0641 | 0.0649 | 0.0546 | 1.07 |
| PEP | 0.4486 | 0.0557 | 0.0708 | 0.0734 | 0.0549 | 1.32 |
| WMT | 0.3740 | 0.0702 | 0.0786 | 0.0798 | 0.0712 | 1.14 |

The largest robust standard error is **132%** of the classical one. Where robust errors exceed the classical ones the classical t ratio is too generous, so the alpha p-values below are optimistic rather than conservative. The Bonferroni conclusion does not change: AAPL is the only survivor either way.

## Does 95% mean 95%?

Every interval above claims 95%. That claim is testable when the true beta is known, so it is simulated: the real market factor history is held fixed and only the error term is regenerated, under normal errors and under heavier Student-t tails. Coverage is the share of replications whose interval contains the truth, and z measures its distance from 95% in binomial standard errors.

| Noise | Method | Coverage | Std error | z | Mean width |
|---|---|---:|---:|---:|---:|
| normal | HC3 t | 94.9% | 0.0070 | -0.1 | 0.390 |
| normal | classical t | 95.0% | 0.0069 | +0.0 | 0.390 |
| normal | wild percentile | 93.8% | 0.0076 | -1.6 | 0.377 |
| t5 | HC3 t | 93.7% | 0.0077 | -1.7 | 0.389 |
| t5 | classical t | 94.2% | 0.0074 | -1.1 | 0.388 |
| t5 | wild percentile | 92.6% | 0.0083 | -2.9 | 0.374 |

Across 1,000 replications every method stays close to its nominal level. Under t5 tails all three undercover slightly and the bootstrap most, which is what theory predicts: resampling cannot recover tail mass the sample does not contain. The shortfall is modest and does not overturn any conclusion drawn above, but it is real and reported rather than rounded away.

## Interval agreement

At least 88.3% of every stock's bootstrap betas fall inside the classical t interval, so the two methods agree on the location of each beta while differing in how wide they claim it is.

![Beta intervals](./beta_intervals.png)

![Residual diagnostics](./residual_diagnostics.png)

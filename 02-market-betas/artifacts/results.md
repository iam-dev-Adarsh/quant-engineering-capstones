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

At a family-wise level of 5% across the ten tests, **1** alpha(s) survive: AAPL.

## One factor against three, out of sample

Both models are fitted on the first 225 months and scored on the last 24. Out-of-sample R2 is measured against the test window's own mean.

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

Adding size and value raises in-sample R2 for **10/10** stocks but the out-of-sample R2 for only **4/10**.

## Interval agreement

At least 88.3% of every stock's bootstrap betas fall inside the classical t interval.

![Beta intervals](./beta_intervals.png)

![Residual diagnostics](./residual_diagnostics.png)

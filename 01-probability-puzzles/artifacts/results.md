# Measured results

Master seed: `1729`. Trials per puzzle: `1,000,000`. Exact answers are `Fraction` values in `src/probability_puzzles/exact.py`; this table shows their decimal form.

## Exact versus simulated

| # | Puzzle | Method | Exact | Simulated | SE | z |
|---:|---|---|---:|---:|---:|---:|
| 1 | Poker flush | Counting | 0.001981 | 0.001911 | 0.000044 | -1.60 |
| 2 | Positive test | Bayes | 0.500000 | 0.501557 | 0.003543 | +0.44 |
| 3 | Monty Hall | Conditioning | 0.666667 | 0.666812 | 0.000471 | +0.31 |
| 4 | Matching hats | Inclusion-exclusion | 0.366667 | 0.366507 | 0.000482 | -0.33 |
| 5 | Shared birthday | Complement | 0.507297 | 0.507012 | 0.000500 | -0.57 |
| 6 | Gambler's ruin | First-step analysis | 0.401300 | 0.400691 | 0.000490 | -1.24 |
| 7 | Broken stick | Geometric probability | 0.250000 | 0.249457 | 0.000433 | -1.25 |
| 8 | Semicircle | Symmetry | 0.750000 | 0.749662 | 0.000433 | -0.78 |
| 9 | Coupon collector | Linearity of expectation | 14.700000 | 14.715692 | 0.006262 | +2.51 |
| 10 | Craps pass line | Conditioning | 0.492929 | 0.492109 | 0.000500 | -1.64 |

**10/10** estimates fall within 3 standard errors. Largest absolute z-score: **2.51**.

## Kelly sizing

1,000 bettors, 1,000 even-money bets each, win probability 0.55. Full Kelly is f* = 2p - 1 = 0.100.

| Staking | Fraction | Final median wealth | Expected log growth per bet |
|---|---:|---:|---:|
| Half Kelly | 0.050 | 47.12x | +0.00375 |
| Full Kelly | 0.100 | 182.92x | +0.00501 |
| Double Kelly | 0.200 | 1.31x | -0.00014 |

**Check:** half Kelly ends at 47.12x and double Kelly at 1.31x. PASS.

![Median wealth by staking rule](./kelly_median_wealth.png)

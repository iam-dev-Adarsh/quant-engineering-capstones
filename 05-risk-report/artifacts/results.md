# A risk report for an ETF portfolio

Provenance: 8 ETFs, 2007-01-03 to 2026-12-08, 241 month-end rebalances, covariance from the 252 days strictly before each decision date.

## The four portfolios

Weights are fixed at each month end and held until the next, so every number
below covers months after a rebalance and nothing else. Sharpe uses the mean
3-month bill rate over the sample.

| Portfolio | Annual return | Volatility | Sharpe | Max drawdown | VaR 95% (1d) | ES 95% (1d) |
|---|---:|---:|---:|---:|---:|---:|
| Equal weight | +6.75% | 11.87% | 0.48 | -32.91% | 1.09% | 1.74% |
| Minimum variance (sample) | +4.33% | 5.88% | 0.48 | -21.57% | 0.58% | 0.86% |
| Minimum variance (Ledoit-Wolf) | +4.81% | 6.14% | 0.54 | -21.71% | 0.59% | 0.90% |
| Risk parity | +5.70% | 7.86% | 0.54 | -23.33% | 0.76% | 1.14% |

Expected shortfall exceeds VaR for every portfolio, as it must: it is the mean
loss on the days worse than the VaR threshold.

## Stress

Losses are cumulative over each window. The stressed VaR rebuilds each
month covariance with every correlation set to 0.9, keeping the individual
volatilities, and reports the worst month.

| Portfolio | Sep 2008 to Feb 2009 | Mar 2020 | VaR 95% at correlation 0.9 |
|---|---:|---:|---:|
| Equal weight | -21.37% | -6.46% | 4.34% |
| Minimum variance (sample) | -3.59% | -0.08% | 1.65% |
| Minimum variance (Ledoit-Wolf) | -3.55% | -1.49% | 1.89% |
| Risk parity | -5.58% | -4.15% | 2.58% |

The correlation floor matters most for the bond-heavy portfolios: minimum
variance holds mostly Treasuries, whose diversification depends on bonds
falling when stocks do, and that is exactly the assumption the floor removes.

## The two checks

| Check | Result |
|---|---|
| Weights use earlier prices only | 48 weights rebuilt from truncated data, 0 changed |
| Equal risk in risk parity | each share within 0.0000 points of 12.5% over 241 months, tolerance 1.0 |

The first check is the one that can fail in a way that costs money. Rebuilding
with the decision day included produces 36 mismatches out of 48, which the
test catches immediately.

The second check is weaker than it looks. Equalising risk on the covariance
matrix is the definition of risk parity, so solving the problem correctly
satisfies it by construction. It does catch a broken solver, which is how it
earned its place here, but it says nothing about whether the covariance
estimate is any good.

## What this does not show

- No costs, slippage or tracking error. Monthly rebalancing of eight ETFs
  would pay a little; sector concentration is the bigger hidden cost.
- The covariance window is fixed at 252 days. Results depend on that choice
  and no other window is reported.
- Stressed VaR assumes normal returns because a synthetic covariance has no
  historical tail to sample from. Real tails are fatter, so it understates.

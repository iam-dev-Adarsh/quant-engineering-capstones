# A risk report for an ETF portfolio

Four ways to mix eight funds, rebalanced at each month end from prices that
existed at that moment, each held for the following month. The report gives
what each portfolio earned, how far it fell, and what it loses when
correlations break down.

Part of the [quant-engineering capstone](../README.md) collection and built to
the [capstone standard](../CONCEPT.md).

## Results at a glance

Sample: SPY, EFA, EEM, IEF, TLT, LQD, GLD and VNQ from 2006, 241 month-end
rebalances, 2007-01-03 to 2026-12-08. Covariance is estimated from the 252
trading days strictly before each decision date. Every number is from
[`artifacts/results.md`](./artifacts/results.md).

| Portfolio | Annual return | Volatility | Sharpe | Max drawdown | VaR 95% (1d) | ES 95% (1d) |
|---|---:|---:|---:|---:|---:|---:|
| Equal weight | +6.75% | 11.87% | 0.48 | -32.91% | 1.09% | 1.74% |
| Minimum variance (sample) | +4.33% | 5.88% | 0.48 | -21.57% | 0.58% | 0.86% |
| Minimum variance (Ledoit-Wolf) | +4.81% | 6.14% | 0.54 | -21.71% | 0.59% | 0.90% |
| Risk parity | +5.70% | 7.86% | 0.54 | -23.33% | 0.76% | 1.14% |

| Portfolio | Sep 2008 to Feb 2009 | Mar 2020 | VaR 95% at correlation 0.9 |
|---|---:|---:|---:|
| Equal weight | -21.37% | -6.46% | 4.34% |
| Minimum variance (sample) | -3.59% | -0.08% | 1.65% |
| Minimum variance (Ledoit-Wolf) | -3.55% | -1.49% | 1.89% |
| Risk parity | -5.58% | -4.15% | 2.58% |

![Growth and drawdown](./artifacts/equity_curve.png)

## How you know it works

| Requirement | Result |
|---|---|
| A table with every number, from months after each rebalance only | 4 portfolios, 7 measures each |
| Each ETF within 1 point of 12.5% of risk parity risk, every month | worst 0.000005 points over 241 months |
| Weights use only earlier prices | 48 weights rebuilt from truncated data, 0 changed |

Both checks have a control that makes them fail, because a test that always
passes proves nothing:

- Including the decision day in the covariance window produces **36 mismatches**
  out of 48 weights, caught at the first cut.
- Running the same risk-share check on **equal weight** reports deviations up to
  27 points, so the check discriminates rather than passing everything.

## The trap in the risk parity criterion

To make every asset carry an equal share of risk on a covariance matrix, the
natural move is to standardise first: divide the matrix by the outer product of
its volatilities and optimise on the correlation matrix. It converges beautifully
and returns weights that are **not risk parity**. Dividing by the outer product
is not a scalar multiple, so equalising risk on one matrix does not equalise it
on the other. On this data that error reached **15.9 points** away from 12.5%.

The project therefore solves on the covariance matrix itself and verifies the
result against that same matrix. Measured, the worst deviation across 241 months
is 5.3e-06 points.

It is worth being blunt about what that check does and does not show. Equalising
risk on the matrix you optimised against is the *definition* of risk parity, so a
correct solver satisfies it by construction. It caught a real bug here, a solver
that silently collapsed to equal weight, but it says nothing about whether the
covariance estimate is any good. The no-look-ahead check is the one that carries
weight.

## Design decisions

**Long only, solved as a programme.** The closed-form minimum variance solution
regularly shorts the very bonds that make the portfolio defensive. Both minimum
variance portfolios are solved as quadratic programmes with a non-negativity
constraint.

**Two covariance estimators.** The plain sample matrix and Ledoit-Wolf
shrinkage. With eight assets and 252 days the sample matrix is well determined,
so shrinkage changes the answer only modestly: it moves the sample minimum
variance book from 92.7% in IEF at one date to a 60/33 split between IEF and
LQD. That is shrinkage doing exactly its job on a near-singular matrix.

**Historical VaR, Gaussian stressed VaR.** Observed daily returns give a real
tail with no distributional assumption. A stressed covariance is synthetic and
has no history to sample, so the normal assumption is used there, labelled, and
the report notes that real tails are fatter.

**Returns after each rebalance only.** The first rebalance needs 252 days of
history, so the traded record starts 2007-01-03 rather than 2006.

## Running it

```
python -m pip install -e ".[dev]"
python -m riskreport.report               # write artifacts
python -m riskreport.report --check       # verify against a fresh run
python -m riskreport.report --refresh-data  # re-download prices and rates
python -m pytest -q
```

Prices and the bill rate are pinned in `data/`, so a clone reproduces the
published numbers offline.

## Layout

```
src/riskreport/
  data.py         download and pin ETF prices and DTB3
  covariance.py   252-day sample and Ledoit-Wolf estimators
  portfolios.py   equal weight, minimum variance, risk parity
  backtest.py     month-end rebalancing, held one month
  metrics.py      return, volatility, Sharpe, drawdown, VaR, ES, stress
  audit.py        no-look-ahead check and the 12.5% risk check
  report.py       artifacts and the --check gate
tests/test_risk.py   19 tests including two negative controls
docs/ENGINEERING.md  defects found while building, and how
```

## What this does not show

- **No costs.** Eight ETFs rebalanced monthly is cheap in commission but the
  minimum variance books concentrate heavily in a few bond funds, so tracking
  and execution risk are the real cost.
- **One window length.** 252 days throughout. A 60- or 756-day window would
  give different answers and neither is reported.
- **Stressed VaR assumes normality**, so it understates a fat tail.
- **Sharpe uses the sample mean bill rate**, not a time-varying one. Using the
  actual monthly rate would lower every Sharpe slightly.

## References

- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for
  large-dimensional covariance matrices. *Journal of Multivariate Analysis*.
- Maillard, S., Roncalli, T. and Teiletche, J. (2010). The properties of equally
  weighted risk contributions portfolios. *Journal of Portfolio Management*.
- Spinu, F. (2013). An algorithm for computing risk parity weights.
- Rockafellar, R. and Uryasev, S. (2000). Optimization of conditional
  value-at-risk. *Journal of Risk*.

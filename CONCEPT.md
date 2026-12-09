# Project concept and delivery plan

This file is the brief every capstone in this archive is built against. It
records what the project must prove, what it measures, and what a reviewer
should be able to check before trusting a single number.

## Purpose

Capstones here are engineering exercises, not trading strategies. Each one
takes a question with a checkable answer, builds the smallest professional
codebase that can answer it, and publishes evidence strong enough to be
challenged: exact derivations, simulations, out-of-sample tests, and written
limits.

A capstone is done when an outside reader can clone the repository, run one
documented command, and reproduce every published number byte for byte.

## What every capstone carries

1. **A stated question and a pass/fail criterion.** Written before the code,
   restated in the README, and enforced by a command that exits non-zero on
   failure.
2. **A primary estimate and its uncertainty.** No point estimate ships without
   a standard error, an interval, or both, and the method for the uncertainty
   is written down rather than implied by a library default.
3. **An independent cross-check.** Where two libraries compute the same
   quantity, they are compared to a stated tolerance. Where two routes exist
   (closed form versus simulation, or model versus bootstrap), both run.
4. **Exact arithmetic where the answer is rational.** Python `Fraction` is the
   reference when a puzzle has a closed form; floats are used only at the
   simulation and display boundary.
5. **Vectorized simulation with no outer loop over trials.** A Python loop
   runs over rounds, streams, or coupon ranks, never over individual trials.
6. **A fixed master seed and named random streams.** Published numbers must be
   reproducible from the seed alone; artifacts are a pure function of inputs.
7. **Tests that can fail.** Each acceptance test states the tolerance it
   applies and why that tolerance is defensible.
8. **Engineering notes.** The traps that changed the code, with the wrong
   number they produced and the evidence that the fix holds.
9. **Documented limits.** Assumptions, conventions, and the ways the result
   could be wrong are in the README, not left to the reader to infer.

## Repository standard

```text
NN-topic/                 one folder per capstone, numbered in build order
  src/<package>/          importable package, typed, no notebook-only code
  tests/                  acceptance tests, runnable without network
  docs/                   derivations and engineering notes
  artifacts/              generated results and charts, committed
  pyproject.toml          pinned dependencies and tool configuration
```

Shared at the root: `README.md`, `LICENSE`, `ruff.toml`, `.gitignore`,
`.gitattributes`, and `.github/workflows/ci.yml`. CI runs lint, tests, and the
acceptance gate on every push.

Style is enforced rather than documented: line length 100, `py310` target
syntax, and the `E4`, `E7`, `E9`, `F`, `I`, `B`, `SIM`, and `UP` rule sets.
Code and generated output are ASCII so that Windows consoles and CI logs read
identically.

## Number discipline

- Numbers in documentation are copied from generated artifacts, never typed
  from memory or estimated.
- Every quoted figure states the seed, sample, and window that produced it.
- Tolerances are declared up front. A test that passes because its tolerance
  was widened after seeing the result is not a test.
- Statistical criteria are described as such. A three-standard-error check is
  evidence against a bug, not a proof of correctness, and false-failure rates
  are stated rather than hidden.

## Project registry

| # | Capstone | Question | Acceptance |
|---:|---|---|---|
| 01 | Interview puzzles, checked by simulation | Do closed-form answers survive a million-trial simulation? | Ten tests at three standard errors on a fixed seed; half Kelly median wealth above double Kelly |
| 02 | Market betas for ten real stocks | How precisely can we measure a stock's sensitivity to the market? | NumPy betas match statsmodels to six decimals; a table with parametric and bootstrap intervals, Bonferroni-adjusted alphas, and out-of-sample R-squared |
| 03 | Forecasting tomorrow's volatility | How much better than a rolling window can EWMA and GARCH forecast variance? | A walk-forward table of QLIKE, MSE and skill for all three forecasts over five unseen years; a test showing no forecast uses its own day's return |
| 04 | A price pipeline with no look-ahead | Can a clean panel, a monthly signal and a backtest be built so that a peek at the future cannot pass the tests? | Truncation passes at 20 cut dates and rejects a forward-looking signal; a separate timing check shows 120 violations when the shift is deleted; pipeline under a second on cached files |
| 05 | A risk report for an ETF portfolio | Four ways to mix eight funds, rebalanced monthly from past data only: what each earned and how far each fell | A table of return, volatility, Sharpe, drawdown, VaR and ES for all four; risk parity shares within 1 point of 12.5% every month; weights unchanged when later prices are removed |

## Adding a capstone

1. Write the question and the acceptance criterion first, and make the
   criterion a command that can fail.
2. Build the exact or reference answer before the fast one.
3. Cross-check with a second implementation before publishing anything.
4. Generate the artifacts from a single seeded command, then copy their
   numbers into the documentation.
5. Write the engineering notes while the traps are fresh; they are the part
   of the deliverable that demonstrates judgment.
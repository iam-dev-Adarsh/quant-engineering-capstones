# Engineering record

Defects found while building this project, in the order they appeared. Each entry
records how the problem was caught, because in several cases the code ran happily
and produced a believable answer.

## 1. The variance ratio was wrong by a factor that scaled with horizon

The first variance ratios printed as 0.0004, 0.0009 and 0.0016. A random walk must
give 1.0, so those numbers were impossible. The denominator was the product
`(n - k + 1) * (n - k)`, which omits the factor of `k` that the summation of `k`
one-day returns introduces. The error grew with the horizon, so the three columns
looked like a clean, dramatic mean-reversion signal rather than a bug.

This is the worst kind of defect in this project: it did not crash, it produced a
publishable-looking table, and it would have supported a false conclusion.

**Fix.** `ratio = variance_k / (k * variance_one)`.

**Guard.** Two known-truth tests in `test_diagnostics.py`. iid noise must give 1.0
at every horizon, and an AR(-0.1) process must match the closed form
`VR(k) = [k + 2 * sum((k - i) * phi**i)] / k` within 0.01 at each horizon. The
second test initially asserted a wrong formula of my own; comparing against
simulated output exposed that, and the closed form came from the theory instead.

## 2. EWMA consumed the return one day too early

`start` was set to `seed_window - 1` while the emitted series was indexed from
`seed_window`, so the first forecast used `r[19]` to update toward day 20 instead
of `r[20]` toward day 21. The discrepancy was invisible in the first value and
grew from the second onward, which is exactly why a spot check of `forecast[0]`
would not have caught it.

**Fix.** Index the loop from `seed_window` and absorb the current day's return
after emitting the forecast.

**Guard.** `test_ewma_forecast_matches_a_hand_computation` unrolls the recursion
by hand and compares every value at 1e-18.

## 3. Integrated GARCH crashed the run

One monthly refit landed on `alpha + beta = 1.0` exactly, the unit-root boundary.
`long_run_variance` is `omega / (1 - alpha - beta)`, so this was a division by
zero and the whole walk-forward died on a legitimate statistical outcome.

**Fix.** `long_run_variance` returns infinity when the gap is below 1e-9, and the
recursion falls back to the sample variance of the same history. `is_integrated`
exposes the condition.

This is a real property of fitting GARCH over many short windows, not a numerical
accident, so it needed a defined behaviour rather than a special case.

## 4. Two test days could not be scored by QLIKE

2 of 1,255 test days had an exactly zero return, making QLIKE infinite. The prices
were genuinely identical on consecutive days; these were real flat closes, not bad
data.

**Fix.** Zero-return days are excluded from QLIKE and retained for MSE, and the
count appears in the report so the two columns are visibly computed on samples
that differ by two days. Clipping the ratio to a floor was rejected: it would have
hidden the difference and silently moved the loss.

## 5. A leakage test that could have passed while doing nothing

The Step 6 requirement is that changing one day's return must not move that day's
forecast or any earlier one. A test written as "the forecasts still look fine"
would pass for a model that peeks at the future.

**Guard.** The test asserts that the *first moved forecast* is strictly after the
perturbed day, and `test_a_leaky_forecaster_would_fail_this_check` runs the same
assertion against a deliberately leaky forecaster and requires it to fail. A test
without a negative control is not evidence.

## 6. Prose assembled from wrapped f-strings

Markdown paragraphs are joined across source lines, so wrapping an f-string
mid-sentence leaves the break in the output. The first generated report contained
"...43 times the" followed by "level statistic".

**Fix.** Wrap at a space that ends one string and begins the next, then inspect the
rendered artifact rather than only the exit code.

## Verification standing behind the published numbers

| Check | Result |
|---|---|
| Tests | 19 pass |
| Lint | clean under project rules |
| `report --check` | exit 0 |
| Determinism | 3 fresh processes give one results.md hash |
| Leakage, rolling | first move strictly after perturbed day |
| Leakage, EWMA | first move strictly after perturbed day |
| Leakage, GARCH | first move strictly after perturbed day |
| Leaky control | correctly rejected |


## The dependency the local machine was hiding

The suite passed on the development machine and failed on the first CI run
with `ImportError: Unable to find a usable engine ... pyarrow is required
for parquet support`.

**Cause.** The pinned cache is a parquet file and `pyarrow` was never declared
as a dependency. It happened to be installed in the development environment,
so `read_parquet` resolved there and nowhere else. A fresh
`pip install volforecast` produced a package that could not read its own data.

**Fix.** `pyarrow>=14.0` is now a runtime dependency rather than a test one,
because the report itself cannot start without it.

**Why it matters.** No number was wrong. The defect was that the numbers were
only reachable from one machine, and only an empty environment could show it.
A local pass is evidence about one machine, not about the package.
## What was not verified

- The skill-score gaps of 3-4% have no confidence interval. A block bootstrap over
  test days is the obvious next step and is not implemented here.
- The GARCH fits use a rolling 3,000-day estimation window. Results are sensitive
  to that choice in principle; it was not varied.
- The comparison uses one asset over one five-year window. It says nothing about
  whether the ranking holds for other indices or other periods.
# Engineering notes

This is not a changelog. It records the design traps that changed the code,
what the failure looked like, and the check that keeps it fixed. Every number
quoted here comes from the fixed seed `1729` and one million trials per puzzle,
unless stated otherwise.

## 1. Cards must be dealt without replacement

**Problem.** A five-card hand sampled one card at a time with replacement has a
flush probability of `4 * (1/4)^5 = 1/256 = 0.00390625`. The exact answer for a
real deck is `33/16660 = 0.00198079`. The naive simulation is 97.2% too high,
and no number of trials can repair a biased sampler.

**Cause.** Suits drawn independently allow the same physical card to appear
twice. That sample space is `52^5` ordered draws with replacement, not
`C(52, 5)` unordered draws without replacement.

**Fix.** `_deal_five_suits` materializes a 52-card deck for a chunk of 250,000
trials and performs a partial Fisher-Yates shuffle. For positions 0 through 4,
swap in a uniformly chosen card from the remaining deck. The first five slots
are then a uniform ordered sample without replacement. The chunk size bounds the
working array at about 13 MB instead of 52 MB for the full million-trial deck.

**Evidence.** The corrected simulator returned `0.001911` with standard error
`0.000044` against the exact `0.001981`, a z-score of `-1.60`.

## 2. A conditional estimate needs its conditional sample size

**Problem.** The positive-test simulator first reported a standard error based
on one million simulated people. Only about 1.98% of them test positive, so
that standard error was roughly seven times too small.

**Cause.** The reported quantity is `P(disease | positive)`, a proportion among
positive tests. The effective sample is the number of positives (`n_positive`
around 19,800), not the population that generated them.

**Fix.** The estimator divides by `n_positive` for both the point estimate and
the standard error. It also raises if a run produces no positives rather than
returning a silent division by zero.

**Evidence.** At the fixed seed: simulated `0.501557`, exact `0.5`, deviation
`0.001557`. With the correct standard error `0.003543`, the 3-SE allowance is
`0.010629`, so the test passes (`z = +0.44`). Had the population size been used,
the allowance would have been `0.0015`, and this correct simulator would have
failed at `z = +3.11`. The denominator changes the verdict, not just the
reported precision.

## 3. Path-dependent games do not need path matrices

**Problem.** Gambler's ruin and craps both run until an absorbing boundary.
The obvious vectorization is a `trials x rounds` matrix and a cumulative sum.
For one million walks and 1,000 rounds that is 8 GB in float64, or 1 GB even in
uint8, with most cells wasted on walks that have already stopped.

**Cause.** Absorption is sequential and state-dependent, so a fixed-width path
is the wrong data structure.

**Fix.** Both games keep only the current state per trial (`position` or
`point`), an `active` mask, and a result flag. Each round advances every live
trial with one vectorized draw, then removes resolved trials with
`np.flatnonzero(active)`. The loop is over rounds, never over trials. A round
budget raises rather than silently truncating unresolved games.

**Evidence.** The gambler's ruin test, the slowest in the suite, takes about
7.4 s for one million walks; the full suite is about 13 s wall time. Memory is
proportional to the number of trials, not to the number of rounds.

## 4. Coupon collection is a sum of waits, not a set-building loop

**Problem.** Simulating "draw boxes until all six coupons are seen" per trial
invites a loop over draws with masks over `trials x 6`, which is awkward to
vectorize and still must track the draw count.

**Cause.** The quantity is the time to collect, and time can be decomposed into
the waits for the 1st, 2nd, ..., 6th new coupon.

**Fix.** While `k` distinct coupons have been seen, the wait for the next new
one is geometric with success probability `k/6`. Sum six vectorized geometric
draws. The Python loop runs over coupon ranks (six iterations), not trials.

**Evidence.** Simulated mean `14.715692`, exact `14.7`, standard error
`0.006262`, `z = +2.51`.

## 5. Kelly sizing is a median story, and the comparison is paired

**Problem.** A mean-wealth plot makes double Kelly look spectacular. The mean
multiple after 1,000 double-Kelly bets is `(0.55 * 1.2 + 0.45 * 0.8)^1000 =
1.02^1000 = 3.98e8`, carried by a tiny number of extreme paths. The typical
bettor is losing ground: expected log growth at `f = 0.20` is `-0.00014` per
bet, giving a theoretical median of about `exp(-0.14) = 0.87x`.

**Fix.** Report the median across bettors at every step, plot wealth on a log
scale, and give all three sizing rules the same coin flips. Sharing the flips
is a paired design: the difference between curves is caused by sizing, not by
different luck. The chart shows median wealth, and the legend carries the final
multiple.

**Evidence.** At the fixed seed: half Kelly ends at `47.12x`, double Kelly at
`1.31x` (a 36x gap), and full Kelly at `182.92x`. The double-Kelly curve stays
near 1x for the whole run. The measured 1.31x differs from the theoretical
0.87x; with 1,000 bettors the simulated median carries sampling error. The
ordering is unaffected.

## 6. Reproducibility needs streams, not a global seed

**Problem.** Independent simulations that all call `numpy.random.seed` inherit
a single global stream. Reordering tests or adding a puzzle then changes every
subsequent result, and a report can quietly drift between runs.

**Fix.** Each simulator asks for a named stream derived from one master seed:
`SeedSequence(seed).spawn(10)` creates independent child sequences, and
`default_rng` owns the state. The report writes no timestamps or machine
metadata, so the artifacts are a pure function of the seed and trial count.

**Evidence.** Two consecutive full report runs wrote byte-identical files:

```text
results.md          SHA-256 575EEB809BA36951FEEC3F4F5624C581A2E8395C346A9F408383AF13292D124F
kelly_median_wealth.png  SHA-256 7B81555CA78121990FC4AEF447DC6B016B445F963A0AFEC9B339E2438710A197
```

## 7. Exactness is a property of the model, not just the arithmetic

**Problem.** Two kinds of false precision are easy here. Floats can contaminate
the exact layer, and an ambiguous puzzle statement can produce a perfectly
exact answer to the wrong question.

**Fix.** `exact.py` uses `Fraction` and integer combinatorics throughout;
floating point appears only when comparing with a simulation or printing. Each
function states its event and conventions. The choices that change answers are
explicit:

- A flush here includes straight flushes: `33/16660`. The poker rank flush
  excludes them and would be `1277/649740`.
- Birthdays are uniform over 365 days with no leap day.
- Monty Hall assumes the host knows the prize, always opens a goat, never opens
  the contestant's door, and always offers the switch.
- Craps is a standard pass-line bet with fair dice.
- Gambler's ruin uses unit even-money bets and stops at 0 or 20.

**Evidence.** Exact arithmetic returned `33/16660`, `1/2`, `2/3`, `11/30`, a
53-digit fraction for the birthday, `79792266297612001/198834690125225002`,
`1/4`, `3/4`, `147/10`, and `244/495`. All ten simulations agree within 3 SE.

## 8. The three-standard-error rule is a gate, not a proof

**Problem.** A fixed threshold invites two opposite mistakes: treating a pass as
proof of correctness, or treating a rare failure as a code bug.

**Fix.** The exact derivation is the source of truth; the simulation is an
independent check. Under a correct model, a single two-sided 3-SE test fails
about 0.27% of the time. Across ten independently reseeded tests the family-wise
rate is roughly 2.7%. The fixed seed makes CI deterministic, but it does not
remove the statistical nature of the criterion, and no multiple-comparison
correction is applied because the brief specifies three standard errors per
puzzle. This trade-off is stated in the README instead of hidden.

## 9. Headless plotting and CI

**Problem.** The chart is generated on a build machine with no display.

**Fix.** `report.py` selects the `Agg` backend before importing pyplot, fixes
the figure size and DPI, and closes the figure. The acceptance command and the
chart generation are the same command, so CI cannot pass tests while shipping a
broken chart.

## Verification log

Local run: Windows, Python 3.12.3, NumPy 2.3.0, matplotlib 3.10.9, pytest 9.2.0.

| Check | Command | Result |
|---|---|---|
| Lint | `python -m ruff check .` | All checks passed |
| Tests | `python -m pytest -q` | 10 passed, about 13 s wall time |
| Acceptance | `python -m probability_puzzles.report --check` | exit 0; 10/10 within 3 SE; 47.12x > 1.31x |
| Reproducibility | report command run twice | byte-identical `results.md` and PNG |

The test seed is `1729`. The report writes
[`../artifacts/results.md`](../artifacts/results.md) and
[`../artifacts/kelly_median_wealth.png`](../artifacts/kelly_median_wealth.png).

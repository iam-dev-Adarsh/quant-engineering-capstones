# 01 - Interview puzzles, checked by simulation

Ten classical probability puzzles, solved exactly with Python `Fraction`s and
then checked against one million NumPy trials each. Every estimate carries its
standard error, and every puzzle has one pytest test that permits at most three
standard errors of deviation. The final experiment compares half, full, and
double Kelly sizing across 1,000 bettors and 1,000 even-money bets.

Part of the [quant engineering capstone archive](../README.md).

## Acceptance criteria

- [x] Ten tests pass on a fixed seed (`1729`).
- [x] All ten estimates sit within three standard errors; largest `|z|` is 2.51.
- [x] Half Kelly median wealth (47.12x) ends above double Kelly (1.31x).
- [x] Two consecutive report runs write byte-identical artifacts.

## The puzzles

All exact answers are `Fraction` objects in
[`src/probability_puzzles/exact.py`](./src/probability_puzzles/exact.py).
The table shows the best readable form of each answer; birthday is the only
one shown as a decimal because its reduced fraction has 53 digits.

| # | Puzzle | Event | Method | Exact | Simulated | z |
|---:|---|---|---|---:|---:|---:|
| 1 | Poker flush | five cards share a suit | Counting | 33/16660 | 0.001911 | -1.60 |
| 2 | Positive test | diseased, given a positive test | Bayes | 1/2 | 0.501557 | +0.44 |
| 3 | Monty Hall | win by switching | Conditioning | 2/3 | 0.666812 | +0.31 |
| 4 | Matching hats | no one gets their own hat | Inclusion-exclusion | 11/30 | 0.366507 | -0.33 |
| 5 | Shared birthday | at least one pair among 23 people | Complement | 0.507297234 | 0.507012 | -0.57 |
| 6 | Gambler's ruin | 10 to 20 before 0 at p = 0.49 | First-step analysis | 79792266297612001/198834690125225002 | 0.400691 | -1.24 |
| 7 | Broken stick | two cuts form a triangle | Geometric probability | 1/4 | 0.249457 | -1.25 |
| 8 | Semicircle | three points lie in some semicircle | Symmetry | 3/4 | 0.749662 | -0.78 |
| 9 | Coupon collector | expected draws to see all six | Linearity of expectation | 147/10 | 14.715692 | +2.51 |
| 10 | Craps pass line | a standard pass-line bet wins | Conditioning | 244/495 | 0.492109 | -1.64 |

Run details, per-puzzle numbers, and the Kelly table are in
[`artifacts/results.md`](./artifacts/results.md), written by the report
command. Exact derivations are in [`docs/DERIVATIONS.md`](./docs/DERIVATIONS.md).

## Kelly sizing result

One thousand bettors each make one thousand even-money bets on a coin that
wins with probability 0.55. All three staking rules see the same coin flips,
so the comparison is paired. Full Kelly is `f* = 2p - 1 = 0.10`.

| Staking | Fraction | Final median wealth | Expected log growth per bet |
|---|---:|---:|---:|
| Half Kelly | 0.05 | **47.12x** | +0.00375 |
| Full Kelly | 0.10 | 182.92x | +0.00501 |
| Double Kelly | 0.20 | **1.31x** | -0.00014 |

Half Kelly's median ends 36 times higher than double Kelly's. Double Kelly
has a negative expected log growth rate, so its typical bettor goes nowhere
while a mean-wealth plot would be dominated by a handful of outliers.

![Median wealth by staking rule](./artifacts/kelly_median_wealth.png)

## How it works

1. **Exact.** Counting, conditioning, inclusion-exclusion, first-step analysis,
   or linearity of expectation gives a closed form. Arithmetic is done with
   `Fraction`; floating point is used only to compare against simulation.
2. **Simulate.** Each estimator draws one million trials with NumPy. No Python
   loop runs over trials: arrays are updated whole, and path-dependent games
   loop over rounds with all live trials advanced together.
3. **Test.** One test per puzzle asserts `|estimate - exact| <= 3 * SE`. The
   seed is fixed, so the suite is a deterministic gate.
4. **Report.** The report command writes the results table and the Kelly chart,
   and `--check` turns the two acceptance criteria into an exit code.

The standard errors are the usual ones for the estimator:

- Bernoulli proportion: `sqrt(p_hat * (1 - p_hat) / n)`.
- Sample mean: `sample_std / sqrt(n)` (coupon collector).
- Positive-test posterior: the sample is the positive tests, so `n` is the
  number of positives, not the population size.

## Run it

Python 3.10 or newer, with NumPy, matplotlib, and pytest.

```bash
cd 01-probability-puzzles
python -m pip install -e ".[dev]"
python -m pytest -q
python -m probability_puzzles.report --check
```

The test suite runs even without installing the package because pytest is
configured with `pythonpath = ["src"]`. The report command needs the package
importable; the editable install above handles it, or set `PYTHONPATH=src`.

The full run takes tens of seconds on a laptop CPU and downloads no data.
`--trials` accepts a smaller count for quick experiments, and `--seed` changes
the master seed.

## Layout

```text
01-probability-puzzles/
  src/probability_puzzles/
    exact.py        closed forms, all Fraction arithmetic
    simulate.py     vectorized Monte Carlo estimators and standard errors
    kelly.py        the 1,000 x 1,000 Kelly sizing experiment
    report.py       results table, chart, and --check gate
  tests/test_puzzles.py   ten statistical acceptance tests
  docs/DERIVATIONS.md     derivations for all ten answers
  docs/ENGINEERING.md     design traps, fixes, and verification evidence
  artifacts/              generated results and chart
```

## Build order and checkpoints

1. `exact.py`: derive each answer as a `Fraction`; no floats. Checkpoint: print
   the ten values and confirm the flush is `33/16660`.
2. `simulate.py`: one vectorized estimator per puzzle. Checkpoint: each
   standard error is positive and of the expected size.
3. `tests/test_puzzles.py`: one test per puzzle at three standard errors.
   Checkpoint: `python -m pytest -q` shows ten passes.
4. `kelly.py`: paired coin flips, median wealth, three sizing rules.
   Checkpoint: half Kelly ends above double Kelly.
5. `report.py`: results table, chart, and `--check`. Checkpoint: exit code 0
   and a chart with the three median curves.

Hints before the full derivations:

- Flush: choose a suit, then five ranks. Decide up front whether straight
  flushes count; this project counts them.
- Positive test: condition on disease status, and remember the denominator is
  all positive tests, not the whole population.
- Monty Hall: switching wins exactly when the first pick was wrong.
- Hats: count permutations with no fixed point by inclusion-exclusion.
- Birthday: take the complement, that all birthdays are distinct.
- Ruin: write `h(i) = p h(i+1) + q h(i-1)` with boundaries 0 and 1; handle
  `p = 1/2` as a separate case.
- Broken stick: the three pieces form a triangle exactly when the longest is
  shorter than 1/2.
- Semicircle: three points fit in a semicircle exactly when one circular gap is
  at least half the circle.
- Coupon collector: add the expected waits `n/(n-k)` for each new coupon.
- Craps: condition on the come-out roll; a point of `t` wins with probability
  `ways(t) / (ways(t) + 6)`.

Full answers: [`docs/DERIVATIONS.md`](./docs/DERIVATIONS.md).

## Conventions and limits

- **Flush** means all five cards share a suit, so straight flushes are
  included. The poker rank "flush" excludes them.
- **Birthdays** are independent and uniform over 365 days; no leap day.
- **Monty Hall** assumes a host who knows the prize location, always opens a
  goat door, never opens the contestant's door, and always offers the switch.
- **Gambler's ruin** uses unit even-money bets and stops at 0 or 20.
- **Craps** uses a standard pass-line bet and fair dice.
- **Coupon collector** is an expectation, so its test compares a sample mean.
- The three-standard-error rule is a statistical check, not a proof. Under a
  correct model each test has about a 0.27% chance of a false failure; across
  ten reseeded tests that is roughly 2.7%. The fixed seed makes the suite
  deterministic but does not remove that property. The exact derivation is the
  source of truth; the simulation is the independent check.
- Kelly ignores transaction costs, bet limits, and parameter uncertainty. The
  coin flips are independent and the payoff is exactly 1:1.

## Engineering notes

The traps that mattered are documented with their fixes in
[`docs/ENGINEERING.md`](./docs/ENGINEERING.md). The short version:

- Five cards must be dealt without replacement. Sampling each card
  independently turns a 0.001981 flush probability into 0.003906, a 97% error
  that no amount of trials can fix.
- The positive-test standard error uses the number of positives. Using one
  million as the denominator makes the test reject a correct simulation.
- Gambler's ruin and craps run as round-wise vectorized state machines.
  A trials-by-rounds path matrix would be gigabytes for no benefit.
- Kelly is judged on median wealth. The mean at double Kelly is about 4e8x,
  carried by rare paths, while the median is near 1x.
- Every simulator gets an independent stream from a master seed. Two report
  runs produced byte-identical `results.md` and PNG files.

## License

MIT. See [LICENSE](../LICENSE).

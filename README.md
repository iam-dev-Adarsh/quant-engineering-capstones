# Quant engineering capstone

Standalone quantitative projects built to the standards of a trading desk:
exact specifications, reproducible measurements, tests that can fail, and
assumptions written down next to the result. Each capstone is self-contained
and runs without external data.

The archive grows one capstone at a time.

| # | Capstone | Core question | Status |
|---:|---|---|---|
| 01 | [Interview puzzles, checked by simulation](./01-probability-puzzles/) | Do closed-form probability answers survive a million-trial simulation? | Complete |
| 02 | [Market betas for ten real stocks](./02-market-betas/) | Which risk exposures and alphas survive multiplicity and an out-of-sample test? | Complete |

See [CONCEPT.md](./CONCEPT.md) for the standard every capstone is built against.

## 02 - Market betas for ten real stocks

Ten large US stocks are regressed on the Fama-French factors over 249 months.
Each stock gets a beta with two independent 95% intervals, an alpha tested with
and without a Bonferroni correction, and a one-factor against three-factor
out-of-sample comparison. The NumPy solver agrees with statsmodels to 1.2e-15.

Measured on the frozen sources:

- Betas span 0.374 (WMT) to 1.136 (AAPL); all ten are estimated to a standard
  error near 0.07.
- Only AAPL's alpha survives Bonferroni (0.0037 to 0.0367); MCD and WMT fall out.
- Adding size and value lifts in-sample R-squared for 10 of 10 stocks. On a
  single holdout it lifts out-of-sample R-squared for only 4 of 10; across 18
  overlapping windows it lifts the mean out-of-sample score for 8 of 10. The
  single-window answer is one draw from a wide distribution, and saying so is
  the point of the study.
- Classical standard errors understate beta uncertainty by up to 32%, and every
  interval method is simulated against a known true beta rather than assumed
  correct.

Start with the [project README](./02-market-betas/README.md), the
[derivations](./02-market-betas/docs/DERIVATIONS.md), and the
[measured results](./02-market-betas/artifacts/results.md).

![Beta intervals](./02-market-betas/artifacts/beta_intervals.png)

## 01 - Interview puzzles, checked by simulation

Ten classical probability puzzles are solved exactly with Python `Fraction`s,
simulated over one million NumPy trials each, and tested to three standard
errors. The project then sizes even-money bets at half, full, and double Kelly
for 1,000 bettors over 1,000 bets and compares median wealth.

Measured on the fixed seed `1729`:

- 10 of 10 exact answers fall within three standard errors; largest `|z|` is 2.51.
- Half Kelly median wealth finishes at 47.12x, above double Kelly at 1.31x.
- Full Kelly reaches 182.92x, with larger dispersion than half Kelly.
- Two consecutive report runs write byte-identical artifacts.

Start with the [project README](./01-probability-puzzles/README.md), the
[derivations](./01-probability-puzzles/docs/DERIVATIONS.md), and the
[measured results](./01-probability-puzzles/artifacts/results.md).

![Kelly median wealth](./01-probability-puzzles/artifacts/kelly_median_wealth.png)

## How the work is checked

- Exact results are derived independently of the simulation. The simulation is
  the check, not the source of truth.
- Every estimate reports a standard error; tests use a pre-declared three
  standard-error tolerance.
- Published numbers are reproducible from a fixed master seed.
- Lint, tests, and the acceptance gate run in CI on every push.
- Design traps and fixes are documented, including the ones that produced
  wrong numbers before they were caught.

## Run a capstone

```bash
cd 01-probability-puzzles
python -m pip install -e ".[dev]"
python -m pytest -q
python -m probability_puzzles.report --check
```

```bash
cd 02-market-betas
python -m pip install -e ".[dev]"
python -m pytest -q
python -m market_betas.report --check
```

Python 3.10 or newer. Project 01 has no network access: NumPy, matplotlib, and
pytest are its only dependencies. Project 02 adds pandas, SciPy, and statsmodels
and downloads its two inputs at run time, so its results follow whatever the
sources currently publish.

## Repository layout

```text
quant-engineering-capstone/
  README.md
  LICENSE
  ruff.toml
  .github/workflows/ci.yml
  01-probability-puzzles/
    src/probability_puzzles/
    tests/
    docs/
    artifacts/
  02-market-betas/
    src/market_betas/
    tests/
    docs/
    artifacts/
```

## Scope

These are engineering capstones, not trading strategies. The Kelly experiment
uses a synthetic coin with a known edge and no costs, limits, or parameter
uncertainty. Its purpose is to show why sizing is judged on the distribution of
outcomes, not on expected value alone. The probability puzzles exist to exercise
exact derivation, vectorized simulation, estimator error, and statistical
acceptance testing in one small codebase.

The beta study describes past returns. It makes no forecast and applies no
transaction costs. Its out-of-sample evidence is reported two ways: a single
24-month split, which is one draw from a wide distribution, and a sweep of 18
overlapping windows, which shows how wide. Those windows overlap, so they are
not independent and carry no p-value; the honest summary is that the
three-factor model wins on average for eight of ten stocks while losing badly in
individual windows.

## License

MIT. See [LICENSE](./LICENSE).

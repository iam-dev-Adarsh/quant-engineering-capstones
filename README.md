# Quant engineering capstone

Standalone quantitative projects built to the standards of a trading desk:
exact specifications, reproducible measurements, tests that can fail, and
assumptions written down next to the result. Each capstone is self-contained
and runs without external data.

The archive grows one capstone at a time.

| # | Capstone | Core question | Status |
|---:|---|---|---|
| 01 | [Interview puzzles, checked by simulation](./01-probability-puzzles/) | Do closed-form probability answers survive a million-trial simulation? | Complete |

See [CONCEPT.md](./CONCEPT.md) for the standard every capstone is built against.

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

Python 3.10 or newer. NumPy, matplotlib, and pytest are the only runtime and
test dependencies. There is no data download and no network access at runtime.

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
```

## Scope

These are engineering capstones, not trading strategies. The Kelly experiment
uses a synthetic coin with a known edge and no costs, limits, or parameter
uncertainty. Its purpose is to show why sizing is judged on the distribution of
outcomes, not on expected value alone. The probability puzzles exist to exercise
exact derivation, vectorized simulation, estimator error, and statistical
acceptance testing in one small codebase.

## License

MIT. See [LICENSE](./LICENSE).

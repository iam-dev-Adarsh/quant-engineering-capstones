# Quant engineering capstone

Standalone quantitative projects built to the standards of a trading desk:
exact specifications, reproducible measurements, tests that can fail, and
assumptions written down next to the result. Each capstone is self-contained.
Projects 02 and 03 pin their downloaded market data in the repository, so they
run offline and reproduce exactly.

The archive grows one capstone at a time.

| # | Capstone | Core question | Status |
|---:|---|---|---|
| 01 | [Interview puzzles, checked by simulation](./01-probability-puzzles/) | Do closed-form probability answers survive a million-trial simulation? | Complete |
| 02 | [Market betas for ten real stocks](./02-market-betas/) | Which risk exposures and alphas survive multiplicity and an out-of-sample test? | Complete |
| 03 | [Forecasting tomorrow's volatility](./03-volatility-forecasts/) | How much better than a rolling window can EWMA and GARCH forecast variance? | Complete |
| 04 | [A price pipeline with no look-ahead](./04-price-pipeline/) | Can a clean panel, signal and backtest be built so a leak cannot pass the tests? | Complete |
| 05 | [A risk report for an ETF portfolio](./05-risk-report/) | Four ways to mix eight funds, monthly from past data only: what each earned and how far each fell | Complete |

See [CONCEPT.md](./CONCEPT.md) for the standard every capstone is built against.

## 05 - A risk report for an ETF portfolio

Eight funds spanning stocks, bonds, gold and property are mixed four ways:
equal weight, minimum variance on a sample covariance, minimum variance on a
Ledoit-Wolf shrunk covariance, and risk parity. Weights are set at each month
end from the 252 days before it and held for the following month.

Measured over 241 rebalances, 2007 to 2026:

- Each ETF carries an equal share of risk parity risk to within 0.000005
  points of 12.5%, every month.
- 48 weights rebuilt from truncated data were unchanged; including the
  decision day changes 36 of them, so the check bites.
- Equal weight earns most (+6.75%, -32.91% drawdown); minimum variance falls
  least (-3.59% in the 2008 crisis against -21.37%).

Start with the [project README](./05-risk-report/README.md), the
[engineering record](./05-risk-report/docs/ENGINEERING.md), and the
[measured results](./05-risk-report/artifacts/results.md).

![Portfolio growth](./05-risk-report/artifacts/equity_curve.png)

## 04 - A price pipeline with no look-ahead


Twenty US stocks and two LSE stocks are joined with the pound-dollar rate
into one panel, cleaned, converted to dollars, ranked monthly on momentum and
traded long-short. Leakage is tested two ways, because there are two
different faults.

Measured on 3,002 rows, 2015 to 2026:

- Truncation passes at 20 of 20 cut dates and rejects a signal built from a
  forward return.
- Deleting the execution shift does **not** fail truncation, because it
  changes no value before the cut. A separate timing check catches it, at 120
  violations.
- All 6 moves over 40% are splits; an audit on the delivered field would have
  found zero, since it is already split-adjusted.
- The backtest grows 1.26x with a Sharpe of 0.18 before costs. Honest, not good.

Start with the [project README](./04-price-pipeline/README.md), the
[engineering record](./04-price-pipeline/docs/ENGINEERING.md), and the
[measured results](./04-price-pipeline/artifacts/results.md).

![Long-short equity](./04-price-pipeline/artifacts/equity_curve.png)

## 03 - Forecasting tomorrow's volatility

EWMA and GARCH(1,1) forecasts of S&P 500 variance are scored walk-forward over
five years they never saw, against a 20-day rolling window, using QLIKE and
squared error. Every forecast is built from earlier days only, and a test
perturbs one day's return to prove it.

Measured on 4,763 log returns of `SPY`, 2008 to 2026:

- The diagnostics split as theory predicts: Ljung-Box is 132 on returns but 5,620
  on squared returns, and excess kurtosis is 14.0.
- Both models beat the baseline, but by a few percent rather than orders of
  magnitude: EWMA scores a 3.72% QLIKE gain, GARCH a 5.40% MSE gain.
- The two losses disagree on the winner for a structural reason, which the
  report explains instead of picking one and hiding the choice.
- Variance ratios of 0.90, 0.82 and 0.76 all point at mean reversion and none is
  significant, so a random walk cannot be rejected.

Start with the [project README](./03-volatility-forecasts/README.md), the
[derivations](./03-volatility-forecasts/docs/DERIVATIONS.md), and the
[measured results](./03-volatility-forecasts/artifacts/results.md).

![Volatility forecasts](./03-volatility-forecasts/artifacts/volatility_forecasts.png)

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

```bash
cd 03-volatility-forecasts
python -m pip install -e ".[dev]"
python -m pytest -q
python -m volforecast.report --check
```

```bash
cd 04-price-pipeline
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pipeline.report --check
```

```bash
cd 05-risk-report
python -m pip install -e ".[dev]"
python -m pytest -q
python -m riskreport.report --check
```

Python 3.10 or newer. Project 01 has no network access: NumPy, matplotlib, and
pytest are its only dependencies. Project 02 adds pandas, SciPy, and statsmodels.
Project 03 adds the `arch` package for GARCH, and project 04 needs pyarrow to
read its parquet cache. All three market projects commit a pinned data cache and
read it by default, so a clone reproduces the published numbers without a
download; `--refresh-data` fetches fresh prices.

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
  03-volatility-forecasts/
    src/volforecast/
    tests/
    docs/
    artifacts/
    data/          pinned SPY cache
  04-price-pipeline/
    src/pipeline/
    tests/
    docs/
    artifacts/
    data/          pinned prices, splits and FX
  05-risk-report/
    src/riskreport/
    tests/
    docs/
    artifacts/
    data/          pinned ETF prices and the bill rate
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

The volatility study forecasts variance and stops there. It does not size
positions, backtest a trading rule, or net out costs. Its skill scores are
point estimates with no confidence interval, so the ordering between EWMA and
GARCH is suggestive rather than settled; the gap between either model and the
rolling window is the part that is robust.

## License

MIT. See [LICENSE](./LICENSE).

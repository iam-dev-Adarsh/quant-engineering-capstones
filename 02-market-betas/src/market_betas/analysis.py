"""Beta intervals, alpha multiplicity, and the out-of-sample factor comparison.

Three questions, and each one has a trap worth stating up front.

Delta intervals
    A 95% interval for beta can be built analytically or by resampling. They
    answer slightly different questions: the analytic interval is exact under
    normal errors, while the resampling interval follows whatever the
    residuals actually look like. Neither is automatically better, so both are
    reported and the study's own simulation measures their coverage.

Multiplicity
    Testing ten alphas at 5% looks for a needle in ten haystacks and then
    reports a needle. Bonferroni keeps the chance of any false positive at 5%
    by testing each alpha at 5%/10. It is conservative when the tests are
    correlated, and these are correlated, so the reported count of survivors
    is a lower bound rather than a point estimate.

Out-of-sample R-squared
    Comparing a one-factor and a three-factor model on the same sample rewards
    extra parameters regardless of merit. Both models are therefore fitted on
    the same earlier window and scored on the same later window, and an
    out-of-sample R-squared can be negative because nothing forces the
    prediction to beat the test-window mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from .data import Dataset
from .regression import (
    Fit,
    beta_interval,
    fit_ols,
    single_factor_design,
    three_factor_design,
    wild_bootstrap_betas,
)

__all__ = [
    "DEFAULT_LEVEL",
    "DEFAULT_DRAWS",
    "BetaRow",
    "OutOfSampleRow",
    "RollingRow",
    "beta_rows",
    "bonferroni",
    "out_of_sample_comparison",
    "rolling_out_of_sample",
]

DEFAULT_LEVEL = 0.95
DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 20060131


@dataclass(frozen=True, slots=True)
class BetaRow:
    """One stock's single-factor regression and its two beta intervals."""

    ticker: str
    fit: Fit
    analytic_interval: tuple[float, float]
    bootstrap_interval: tuple[float, float]
    bootstrap_betas: NDArray[np.float64]

    @property
    def bootstrap_median(self) -> float:
        return float(np.median(self.bootstrap_betas))

    @property
    def bootstrap_standard_deviation(self) -> float:
        return float(np.std(self.bootstrap_betas, ddof=1))


def _wild_resampling(
    market: NDArray[np.float64],
    response: NDArray[np.float64],
    draws: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Wild-bootstrap betas: fixed factors, residuals with random signs."""
    return wild_bootstrap_betas(market, response, draws, rng)


def beta_rows(
    dataset: Dataset,
    draws: int = DEFAULT_DRAWS,
    level: float = DEFAULT_LEVEL,
    seed: int = DEFAULT_SEED,
) -> list[BetaRow]:
    """Regress every stock on the market and build both beta intervals.

    Each ticker gets its own generator derived from the master seed, so adding
    or reordering a ticker cannot move the numbers reported for the others.
    """
    market = dataset.factors["Mkt-RF"].to_numpy()
    design = single_factor_design(market)
    excess = dataset.excess_returns
    children = np.random.SeedSequence(seed).spawn(len(dataset.tickers))

    rows: list[BetaRow] = []
    for ticker, child in zip(dataset.tickers, children, strict=True):
        response = excess[ticker].to_numpy()
        fit = fit_ols(design, response)
        rng = np.random.default_rng(child)
        betas = _wild_resampling(market, response, draws, rng)
        lower, upper = np.percentile(betas, [100 * (1 - level) / 2.0, 100 * (1 + level) / 2.0])
        rows.append(
            BetaRow(
                ticker=ticker,
                fit=fit,
                analytic_interval=beta_interval(fit, level),
                bootstrap_interval=(float(lower), float(upper)),
                bootstrap_betas=betas,
            )
        )
    return rows


def bonferroni(p_values: list[float]) -> list[float]:
    """Bonferroni-adjusted p-values, capped at 1.

    Multiplying by the number of tests controls the family-wise error rate
    without assuming the tests are independent. Correlated tests make this
    conservative, which is the accepted price of a guarantee.
    """
    count = len(p_values)
    if count == 0:
        raise ValueError("bonferroni needs at least one p-value")
    return [min(1.0, float(p) * count) for p in p_values]


@dataclass(frozen=True, slots=True)
class OutOfSampleRow:
    """How well one- and three-factor models predict a held-out window."""

    ticker: str
    in_sample_r_squared_one: float
    in_sample_r_squared_three: float
    out_of_sample_r_squared_one: float
    out_of_sample_r_squared_three: float

    @property
    def in_sample_gain(self) -> float:
        return self.in_sample_r_squared_three - self.in_sample_r_squared_one

    @property
    def out_of_sample_gain(self) -> float:
        return self.out_of_sample_r_squared_three - self.out_of_sample_r_squared_one


def _out_of_sample_r_squared(actual: NDArray[np.float64], predicted: NDArray[np.float64]) -> float:
    """1 - SSR/SST against the held-out window's own mean.

    Negative values mean the model did worse than predicting the average
    return of the test window, which is the honest baseline.
    """
    residuals = actual - predicted
    total = actual - actual.mean()
    return float(1.0 - (residuals @ residuals) / (total @ total))


def out_of_sample_comparison(dataset: Dataset, holdout_months: int = 24) -> list[OutOfSampleRow]:
    """Fit one- and three-factor models on the early window, score the late one.

    Both models see identical training data and identical test data, so the
    difference in out-of-sample R-squared is attributable to the extra factors
    rather than to a different split or a different baseline.
    """
    months = len(dataset.months)
    if not 0 < holdout_months < months - 10:
        raise ValueError(f"holdout_months={holdout_months} leaves too little training data")
    split = months - holdout_months

    factors = dataset.factors
    market = factors["Mkt-RF"].to_numpy()
    one = single_factor_design(market)
    three = three_factor_design(market, factors["SMB"].to_numpy(), factors["HML"].to_numpy())

    excess = dataset.excess_returns
    rows: list[OutOfSampleRow] = []
    for ticker in dataset.tickers:
        response = excess[ticker].to_numpy()
        train, test = slice(0, split), slice(split, None)

        fit_one = fit_ols(one[train], response[train])
        fit_three = fit_ols(three[train], response[train])

        predicted_one = one[test] @ fit_one.coefficients
        predicted_three = three[test] @ fit_three.coefficients
        actual = response[test]

        rows.append(
            OutOfSampleRow(
                ticker=ticker,
                in_sample_r_squared_one=fit_one.r_squared,
                in_sample_r_squared_three=fit_three.r_squared,
                out_of_sample_r_squared_one=_out_of_sample_r_squared(actual, predicted_one),
                out_of_sample_r_squared_three=_out_of_sample_r_squared(actual, predicted_three),
            )
        )
    return rows


@dataclass(frozen=True, slots=True)
class RollingRow:
    """How one stock fares across many held-out windows."""

    ticker: str
    windows: int
    mean_gain: float
    positive_share: float
    worst_gain: float
    best_gain: float


def rolling_out_of_sample(
    dataset: Dataset,
    train_months: int = 120,
    holdout_months: int = 24,
    step_months: int = 6,
) -> list[RollingRow]:
    """Score the three-factor gain over every overlapping train/test split.

    A single split answers "did this one window favor the bigger model", which
    depends on where the window lands. Stepping through the sample gives the
    distribution of that answer instead of one draw from it.

    Windows overlap, so the results are not independent and no significance
    claim is attached. The positive share is a description of stability, not a
    p-value.
    """
    months = len(dataset.months)
    span = train_months + holdout_months
    if span > months:
        raise ValueError(f"train {train_months} plus holdout {holdout_months} exceeds {months} months")

    factors = dataset.factors
    one = single_factor_design(factors["Mkt-RF"].to_numpy())
    three = three_factor_design(
        factors["Mkt-RF"].to_numpy(),
        factors["SMB"].to_numpy(),
        factors["HML"].to_numpy(),
    )

    windows = [
        (slice(start, start + train_months), slice(start + train_months, start + span))
        for start in range(0, months - span + 1, step_months)
    ]
    if not windows:
        raise ValueError("no complete window fits in the sample")

    excess = dataset.excess_returns
    rows: list[RollingRow] = []
    for ticker in dataset.tickers:
        response = excess[ticker].to_numpy()
        gains = np.empty(len(windows), dtype=np.float64)
        for index, (train, test) in enumerate(windows):
            fit_one = fit_ols(one[train], response[train])
            fit_three = fit_ols(three[train], response[train])
            actual = response[test]
            gains[index] = _out_of_sample_r_squared(
                actual, three[test] @ fit_three.coefficients
            ) - _out_of_sample_r_squared(actual, one[test] @ fit_one.coefficients)

        rows.append(
            RollingRow(
                ticker=ticker,
                windows=len(windows),
                mean_gain=float(gains.mean()),
                positive_share=float((gains > 0).mean()),
                worst_gain=float(gains.min()),
                best_gain=float(gains.max()),
            )
        )
    return rows

def adjusted_r_squared(r_squared: float, n: int, k: int) -> float:
    """Penalize R-squared for the number of fitted parameters."""
    return float(1.0 - (1.0 - r_squared) * (n - 1) / (n - k))


def normality_p_value(residuals: NDArray[np.float64]) -> float:
    """Jarque-Bera style frontier check via the sample third and fourth moments."""
    centred = residuals - residuals.mean()
    sigma = centred.std(ddof=0)
    n = centred.size
    skew = float((centred**3).mean() / sigma**3)
    kurtosis = float((centred**4).mean() / sigma**4 - 3.0)
    statistic = n / 6.0 * (skew**2 + kurtosis**2 / 4.0)
    return float(stats.chi2.sf(statistic, 2))

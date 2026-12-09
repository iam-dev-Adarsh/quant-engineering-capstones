"""Least-squares regression against the factor model, computed in NumPy.

Every number the study reports comes from this module. statsmodels appears
only in the tests, as an independent judge: if both libraries derive the same
statistic from the same data, a disagreement is a bug in one of them, and the
six-decimal parity requirement is what catches it.

Conventions
    Excess returns on the left, factors on the right, an intercept always in
    column zero. The intercept is the financial alpha and the first slope is
    the market beta.

    The residual variance uses n - k degrees of freedom. Dividing by n instead
    biases every standard error downward by a factor sqrt(n / (n - k)), which
    is small for 249 months and fatal for the six-decimal check.

    The covariance of the estimates is sigma^2 (XᵀX)^-1. Inverting with the
    normal equations squares the condition number of X; that is tolerable here
    because the design is well conditioned after centering, but the QR path is
    used for the coefficients themselves so the slopes do not inherit that
    conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

__all__ = ["Fit", "beta_interval", "fit_ols", "wild_bootstrap_betas", "single_factor_design"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Fit:
    """Ordinary least squares result with everything the study reports."""

    coefficients: FloatArray
    standard_errors: FloatArray
    t_values: FloatArray
    p_values: FloatArray
    residuals: FloatArray
    fitted: FloatArray
    r_squared: float
    adjusted_r_squared: float
    residual_std_error: float
    degrees_of_freedom: int
    covariance: FloatArray

    @property
    def alpha(self) -> float:
        return float(self.coefficients[0])

    @property
    def alpha_p_value(self) -> float:
        return float(self.p_values[0])

    @property
    def alpha_standard_error(self) -> float:
        return float(self.standard_errors[0])

    @property
    def beta(self) -> float:
        return float(self.coefficients[1])

    @property
    def beta_standard_error(self) -> float:
        return float(self.standard_errors[1])


def single_factor_design(market_excess: FloatArray) -> FloatArray:
    """Intercept first, then the market excess return."""
    column = np.asarray(market_excess, dtype=np.float64).reshape(-1, 1)
    return np.hstack([np.ones_like(column), column])


def three_factor_design(
    market_excess: FloatArray,
    size: FloatArray,
    value: FloatArray,
) -> FloatArray:
    """Intercept, market, size, and value."""
    columns = [np.ones(len(market_excess), dtype=np.float64), market_excess, size, value]
    return np.column_stack([np.asarray(column, dtype=np.float64) for column in columns])


def fit_ols(design: FloatArray, response: FloatArray) -> Fit:
    """Fit y = X b and return coefficients with the usual inferential statistics.

    Solved by least squares on the design matrix directly rather than through
    the normal equations, so the reported slopes are not squared-conditioned.
    """
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(response, dtype=np.float64).reshape(-1)

    if x.ndim != 2:
        raise ValueError(f"design must be 2-D, got shape {x.shape}")
    n, k = x.shape
    if y.shape != (n,):
        raise ValueError(f"response has shape {y.shape}, expected ({n},)")
    if n <= k:
        raise ValueError(f"need more observations than parameters, have n={n} k={k}")

    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < k:
        raise ValueError(f"design is rank deficient: rank {rank} of {k}")

    fitted = x @ coefficients
    residuals = y - fitted

    dof = n - k
    sigma_squared = float(residuals @ residuals) / dof
    xtx_inverse = np.linalg.inv(x.T @ x)
    covariance = sigma_squared * xtx_inverse
    standard_errors = np.sqrt(np.diag(covariance))

    if not np.all(standard_errors > 0.0):
        raise ValueError("a slope has zero standard error; the response is constant")

    t_values = coefficients / standard_errors
    p_values = 2.0 * stats.t.sf(np.abs(t_values), dof)

    centered = y - y.mean()
    total_sum_squares = float(centered @ centered)
    residual_sum_squares = float(residuals @ residuals)

    # A constant response has no variance to explain; R^2 is undefined, not 1.
    if total_sum_squares == 0.0:
        raise ValueError("response is constant, R-squared is undefined")

    r_squared = 1.0 - residual_sum_squares / total_sum_squares
    adjusted = 1.0 - (residual_sum_squares / dof) / (total_sum_squares / (n - 1))

    return Fit(
        coefficients=coefficients,
        standard_errors=standard_errors,
        t_values=t_values,
        p_values=p_values,
        residuals=residuals,
        fitted=fitted,
        r_squared=float(r_squared),
        adjusted_r_squared=float(adjusted),
        residual_std_error=float(np.sqrt(sigma_squared)),
        degrees_of_freedom=dof,
        covariance=covariance,
    )


def _sandwich(design: FloatArray, residuals: FloatArray, weights: FloatArray) -> FloatArray:
    """Meat-and-bread covariance: (X'X)^-1 X' diag(w e^2) X (X'X)^-1.

    The classical covariance assumes the residual variance is the same in every
    observation. Financial residuals are not: volatility clusters, so months
    that follow a shock have larger errors. This estimator lets each
    observation carry its own variance instead.
    """
    meat = (design * (weights * residuals**2)[:, None]).T @ design
    bread = np.linalg.inv(design.T @ design)
    return bread @ meat @ bread


def hc_covariance(
    design: FloatArray,
    residuals: FloatArray,
    variant: str = "HC1",
) -> FloatArray:
    """Heteroskedasticity-consistent covariance.

    HC1 divides the squared residuals by the finite-sample factor n / (n - k),
    which keeps the estimator close to the classical one when the residuals are
    in fact homoscedastic. HC3 divides each squared residual by (1 - h_i)^2
    using the leverage h_i, which is the better choice at small n and for
    observations with high leverage.
    """
    n, k = design.shape
    leverage = np.einsum("ij,jk,ik->i", design, np.linalg.inv(design.T @ design), design)

    if variant == "HC1":
        weights = np.full(n, n / (n - k))
    elif variant == "HC3":
        if np.any(leverage > 1.0 - 1e-12):
            raise ValueError("a leverage of 1 makes the HC3 correction undefined")
        weights = 1.0 / (1.0 - leverage) ** 2
    else:
        raise ValueError(f"unknown variant {variant!r}, expected 'HC1' or 'HC3'")

    return _sandwich(design, residuals, weights)


def newey_west_covariance(
    design: FloatArray,
    residuals: FloatArray,
    lags: int,
) -> FloatArray:
    """Newey-West HAC covariance with Bartlett weights.

    Monthly stock returns carry little autocorrelation, but the estimator costs
    nothing and removes the assumption entirely. The Bartlett weight (1 - j/(L+1))
    guarantees the result is positive semi-definite, which a raw sum of lagged
    cross-products does not.

    The default lag rule is the usual floor(4 (n/100)^(2/9)).
    """
    n = design.shape[0]
    if not 0 <= lags < n:
        raise ValueError(f"lags must lie in [0, {n}), got {lags}")

    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)

    bread = np.linalg.inv(design.T @ design)
    return bread @ meat @ bread


def default_lags(n: int) -> int:
    """Newey-West lag order from the sample size."""
    return max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))


def robust_standard_errors(
    design: FloatArray,
    residuals: FloatArray,
    method: str = "HC3",
) -> FloatArray:
    """Standard errors from a named covariance estimator."""
    n = design.shape[0]
    if method == "HC1":
        covariance = hc_covariance(design, residuals, "HC1")
    elif method == "HC3":
        covariance = hc_covariance(design, residuals, "HC3")
    elif method == "HAC":
        covariance = newey_west_covariance(design, residuals, default_lags(n))
    else:
        raise ValueError(f"unknown method {method!r}, expected HC1, HC3, or HAC")
    return np.sqrt(np.diag(covariance))

def beta_interval(fit: Fit, level: float = 0.95) -> tuple[float, float]:
    """Classical t interval for the market beta.

    beta_hat +- t_{dof, (1+level)/2} * se(beta_hat). The interval is symmetric
    in beta, which is exact for the usual normal-errors model and the benchmark
    every resampling interval is measured against.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must lie in (0, 1), got {level}")
    quantile = float(stats.t.ppf(0.5 + level / 2.0, fit.degrees_of_freedom))
    half_width = quantile * fit.beta_standard_error
    return fit.beta - half_width, fit.beta + half_width


def wild_bootstrap_betas(
    market_excess: FloatArray,
    response: FloatArray,
    draws: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Beta from each of `draws` residual (wild) bootstrap replications.

    The design is held fixed and the fitted response is perturbed by the
    observed residuals. Because the factor sequence is unchanged across
    replications, the resampling variability isolates the noise in the returns
    rather than mixing in variability from redrawing the factors.

    Each batch is solved in closed form with centered sums, which is exact for
    the simple regression and avoids any library call per replication.
    """
    x = np.asarray(market_excess, dtype=np.float64).reshape(-1)
    y = np.asarray(response, dtype=np.float64).reshape(-1)
    if x.shape != y.shape:
        raise ValueError(f"market and response lengths differ: {x.shape} vs {y.shape}")
    if draws <= 0:
        raise ValueError(f"draws must be positive, got {draws}")

    design = single_factor_design(x)
    fit = fit_ols(design, y)
    residuals = fit.residuals
    fitted = fit.fitted

    n = x.size
    total = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, _BOOTSTRAP_BATCH):
        stop = min(start + _BOOTSTRAP_BATCH, draws)
        weights = rng.choice(WEIGHTS, size=(stop - start, n))
        perturbed = fitted[None, :] + weights * residuals[None, :]
        total[start:stop] = _slope_rows(x, perturbed)
    return total


WEIGHTS = np.array([-1.0, 1.0])  # Rademacher: each residual keeps or flips sign
_BOOTSTRAP_BATCH = 2_000


def _slope_rows(x: FloatArray, responses: FloatArray) -> FloatArray:
    """Simple-regression slope for every row of a batch of responses."""
    x_centered = x - x.mean()
    sxx = float(x_centered @ x_centered)
    products = (responses - responses.mean(axis=1, keepdims=True)) * x_centered[None, :]
    return products.sum(axis=1) / sxx

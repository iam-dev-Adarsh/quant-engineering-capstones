"""Coverage study: does each interval actually cover the true beta 95% of the time?

An interval method is only as good as its stated level. This module builds data
from a regression whose true beta is known, rebuilds every candidate interval on
each replication, and counts how often the interval contains the truth.

Two residual shapes are simulated. Normal errors test the method under its own
assumptions; Student-t errors with five degrees of freedom test it when the
tails are heavier than anything a normal-based interval expects. Financial
returns look much more like the second.

The design deliberately holds the market factor fixed at its empirical values
and regenerates only the error term, which is the same conditional statement
the bootstrap makes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from .regression import Fit, fit_ols, single_factor_design

__all__ = ["CoverageResult", "coverage_study"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CoverageResult:
    """Empirical coverage of each interval method for one noise shape."""

    method: str
    noise: str
    replications: int
    coverage: float
    mean_width: float

    @property
    def standard_error(self) -> float:
        """Binomial standard error on the coverage estimate."""
        p = self.coverage
        return float(np.sqrt(p * (1.0 - p) / self.replications))

    @property
    def z_score(self) -> float:
        """Distance from the nominal level in standard errors."""
        return float((self.coverage - 0.95) / self.standard_error)


def _draw_noise(rng: np.random.Generator, size: int, noise: str) -> FloatArray:
    """Unit-variance noise, standardised so the regression scale is comparable."""
    if noise == "normal":
        return rng.standard_normal(size)
    if noise == "t5":
        raw = rng.standard_t(5, size)
        return raw / np.sqrt(5.0 / 3.0)
    raise ValueError(f"unknown noise {noise!r}, expected 'normal' or 't5'")


def _wild_betas(
    design: FloatArray,
    fitted: FloatArray,
    residuals: FloatArray,
    draws: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Slopes from a wild bootstrap of the fitted values, vectorized in batches.

    For a two-column design the slope has a closed form in centered sums, so a
    whole batch of replications reduces to two matrix products. Solving each
    replication separately would make the study unusable.
    """
    slopes, _intercepts = _closed_form_slopes(design[:, 1], fitted, residuals, draws, rng)
    return slopes


def _closed_form_slopes(
    x: FloatArray,
    fitted: FloatArray,
    residuals: FloatArray,
    draws: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    """Batch slopes and intercepts of y* on [1, x] with closed-form algebra."""
    batch = 5_000
    slopes = np.empty(draws, dtype=np.float64)
    intercepts = np.empty(draws, dtype=np.float64)
    x_centered = x - x.mean()
    sxx = float(x_centered @ x_centered)

    for start in range(0, draws, batch):
        stop = min(start + batch, draws)
        count = stop - start
        signs = rng.choice((-1.0, 1.0), size=(count, x.size))
        star = fitted[None, :] + signs * residuals[None, :]
        star_centered = star - star.mean(axis=1, keepdims=True)
        slope = (star_centered @ x_centered) / sxx
        slopes[start:stop] = slope
        intercepts[start:stop] = star.mean(axis=1) - slope * x.mean()

    return slopes, intercepts



def coverage_study(
    market: FloatArray,
    true_beta: float = 1.0,
    true_alpha: float = 0.0,
    sigma: float = 0.07,
    replications: int = 1000,
    bootstrap_draws: int = 1000,
    noise: str = "t5",
    level: float = 0.95,
    seed: int = 31415,
) -> list[CoverageResult]:
    """Simulate the sampling distribution and measure coverage.

    The design is the real market factor history, so the leverage pattern is
    the one the study actually faces. Only the error term is regenerated.

    `bootstrap_draws` must be large. At a few hundred draws the percentile
    interval loses coverage purely to Monte Carlo noise in its own quantiles: the
    simulation measured 0.923 at 200 draws and 0.952 at 2000 draws on identical
    data. That is a property of the simulation, not of the interval, and leaving
    it small would have produced a false finding that the bootstrap breaks down.
    """
    design = single_factor_design(market)
    n = design.shape[0]
    children = np.random.SeedSequence(seed).spawn(replications)

    covered = {"classical t": 0, "wild percentile": 0, "HC3 t": 0}
    widths = {"classical t": [], "wild percentile": [], "HC3 t": []}
    quantile = float(stats.t.ppf(0.5 + level / 2.0, n - 2))

    for child in children:
        rng = np.random.default_rng(child)
        response = true_alpha + true_beta * market + sigma * _draw_noise(rng, n, noise)
        fit: Fit = fit_ols(design, response)

        half = quantile * fit.beta_standard_error
        intervals = {
            "classical t": (fit.beta - half, fit.beta + half),
            "HC3 t": _hc3_interval(fit, design, quantile),
            "wild percentile": _percentile_interval(
                design, fit, bootstrap_draws, rng, level
            ),
        }

        for name, (low, high) in intervals.items():
            covered[name] += int(low <= true_beta <= high)
            widths[name].append(high - low)

    return [
        CoverageResult(
            method=name,
            noise=noise,
            replications=replications,
            coverage=covered[name] / replications,
            mean_width=float(np.mean(widths[name])),
        )
        for name in covered
    ]


def _hc3_interval(fit: Fit, design: FloatArray, quantile: float) -> tuple[float, float]:
    """Classical t interval using the HC3 standard error."""
    from .regression import robust_standard_errors

    errors = robust_standard_errors(design, fit.residuals, "HC3")
    half = quantile * float(errors[1])
    return fit.beta - half, fit.beta + half


def _percentile_interval(
    design: FloatArray,
    fit: Fit,
    draws: int,
    rng: np.random.Generator,
    level: float,
) -> tuple[float, float]:
    """Percentile interval from a wild bootstrap."""
    slopes = _wild_betas(design, fit.fitted, fit.residuals, draws, rng)
    low, high = np.percentile(slopes, [100 * (1 - level) / 2.0, 100 * (1 + level) / 2.0])
    return float(low), float(high)

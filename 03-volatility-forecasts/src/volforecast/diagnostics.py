"""Stylised facts: autocorrelation, fat tails, unit roots, and variance ratios.

Every test here answers whether a volatility model is worth building. Returns
are expected to show no autocorrelation while squared returns show a lot; that
split is the entire premise of GARCH.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

__all__ = [
    "LJUNG_BOX_LAGS",
    "Kurtosis",
    "LjungBoxResult",
    "UnitRootResult",
    "VarianceRatioResult",
    "kurtosis",
    "ljung_box",
    "unit_root",
    "variance_ratio",
]

LJUNG_BOX_LAGS = 20


@dataclass(frozen=True, slots=True)
class LjungBoxResult:
    """Ljung-Box statistic on one series."""

    label: str
    lags: int
    statistic: float
    p_value: float

    @property
    def rejects(self) -> bool:
        """True when serial correlation at the tested lags is significant at 5%."""
        return self.p_value < 0.05


@dataclass(frozen=True, slots=True)
class Kurtosis:
    """Excess kurtosis, which is zero for a normal distribution."""

    value: float
    standard_error: float

    @property
    def z_score(self) -> float:
        """Distance from normality in large-sample standard errors.

        The standard error is sqrt(24/n), which understates the true error for
        fat-tailed data, so this says "far from normal" rather than acting as a
        formal test.
        """
        return self.value / self.standard_error if self.standard_error else float("inf")


@dataclass(frozen=True, slots=True)
class UnitRootResult:
    """Augmented Dickey-Fuller test outcome."""

    label: str
    statistic: float
    p_value: float
    lags: int
    observations: int

    @property
    def rejects_unit_root(self) -> bool:
        """True when the null of a unit root is rejected at 5%."""
        return self.p_value < 0.05


@dataclass(frozen=True, slots=True)
class VarianceRatioResult:
    """Lo-MacKinlay variance ratio and its robust z statistic."""

    horizon: int
    ratio: float
    z_statistic: float
    p_value: float

    @property
    def is_one(self) -> bool:
        """True when the ratio is statistically indistinguishable from 1."""
        return self.p_value >= 0.05


def kurtosis(returns: pd.Series) -> Kurtosis:
    """Excess kurtosis with its large-sample standard error."""
    values = np.asarray(returns, dtype="float64")
    if values.size < 4:
        raise ValueError("need at least four observations")
    excess = float(stats.kurtosis(values, fisher=True, bias=False))
    return Kurtosis(value=excess, standard_error=float(np.sqrt(24.0 / values.size)))


def ljung_box(series: pd.Series, label: str, lags: int = LJUNG_BOX_LAGS) -> LjungBoxResult:
    """Ljung-Box portmanteau test up to `lags`.

    The statistic is reported at the largest lag, which is the usual summary.
    Testing twenty lags one at a time and reporting the smallest p-value would
    be a multiple-comparison error, so that is not done.
    """
    frame = acorr_ljungbox(series, lags=[lags], return_df=True)
    return LjungBoxResult(
        label=label,
        lags=lags,
        statistic=float(frame["lb_stat"].iloc[-1]),
        p_value=float(frame["lb_pvalue"].iloc[-1]),
    )


def unit_root(series: pd.Series, label: str) -> UnitRootResult:
    """ADF test with the lag length chosen by the Schwarz criterion.

    The null is a unit root. A small p-value means the series looks stationary,
    which prices should not and returns should.
    """
    # result_object=False pins the tuple form; the default switches in statsmodels 0.16.
    statistic, p_value, used_lags, observations, _critical, _ic = adfuller(
        series, autolag="BIC", regression="c", result_object=False
    )
    return UnitRootResult(
        label=label,
        statistic=float(statistic),
        p_value=float(p_value),
        lags=int(used_lags),
        observations=int(observations),
    )


def variance_ratio(
    returns: pd.Series, horizons: tuple[int, ...] = (2, 5, 10)
) -> list[VarianceRatioResult]:
    """Lo-MacKinlay variance ratios with a heteroskedasticity-robust z statistic.

    Under a random walk the variance of k-day returns is k times the one-day
    variance, so the ratio is 1. Below 1 indicates mean reversion, above 1
    indicates momentum. Overlapping k-day windows are what make the naive test
    wrong; the unbiased denominator below and the delta-method variance are the
    standard correction.
    """
    values = np.asarray(returns, dtype="float64")
    values = values[np.isfinite(values)]
    n = values.size
    if n < 4:
        raise ValueError("need at least four returns")

    mean = values.mean()
    demeaned = values - mean
    variance_one = float(demeaned @ demeaned) / (n - 1)
    delta = float(np.sum(demeaned**4)) / (float(np.sum(demeaned**2)) ** 2)

    results: list[VarianceRatioResult] = []
    for horizon in horizons:
        if horizon < 2:
            raise ValueError(f"horizon must be at least 2, got {horizon}")
        if horizon >= n:
            raise ValueError(f"horizon {horizon} is too long for {n} returns")

        # Sum the overlapping k-day returns, then take their variance with the
        # unbiased denominator. The sum of k one-day returns has variance k times
        # the one-day variance under a random walk, so dividing by k*V1 puts the
        # ratio at 1 there. Omitting that factor of k is the easy mistake and it
        # scales the answer linearly with the horizon.
        rolling = np.convolve(values, np.ones(horizon), mode="valid")
        count = n - horizon + 1
        variance_k = float(np.sum((rolling - horizon * mean) ** 2)) / (count - 1)
        ratio = variance_k / (horizon * variance_one)
        z = (ratio - 1.0) / float(np.sqrt(2.0 * (horizon - 1) * delta))
        results.append(
            VarianceRatioResult(
                horizon=horizon,
                ratio=float(ratio),
                z_statistic=float(z),
                p_value=float(2.0 * stats.norm.sf(abs(z))),
            )
        )
    return results

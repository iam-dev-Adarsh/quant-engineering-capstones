"""Performance and risk measures for a daily return series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "CONFIDENCE",
    "STRESS_WINDOWS",
    "Metrics",
    "annualised_return",
    "annualised_volatility",
    "expected_shortfall",
    "maximum_drawdown",
    "metrics",
    "sharpe_ratio",
    "stressed_value_at_risk",
    "value_at_risk",
    "worst_correlation",
]

TRADING_DAYS = 252
CONFIDENCE = 0.95

STRESS_WINDOWS = {
    "Sep 2008 to Feb 2009": ("2008-09-01", "2009-02-28"),
    "Mar 2020": ("2020-03-01", "2020-03-31"),
}


def annualised_return(daily: pd.Series) -> float:
    """Geometric annualised return from daily returns."""
    if len(daily) == 0:
        return 0.0
    growth = float((1.0 + daily).prod())
    years = len(daily) / TRADING_DAYS
    if growth <= 0:
        return -1.0
    return float(growth ** (1.0 / years) - 1.0)


def annualised_volatility(daily: pd.Series) -> float:
    """Standard deviation of daily returns scaled by root time."""
    if len(daily) < 2:
        return 0.0
    return float(daily.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(daily: pd.Series, annual_risk_free_percent: float = 0.0) -> float:
    """Annualised excess return per unit of annualised volatility.

    `annual_risk_free_percent` is an annual percentage, matching how DTB3 is
    published, for example 4.23 for 4.23 percent. Passing a rate as a fraction
    would understate it by a hundred; the unit is in the argument name so the
    call site cannot get it wrong silently.
    """
    daily_rf = annual_risk_free_percent / 100.0 / TRADING_DAYS
    excess = daily - daily_rf
    if len(excess) < 2:
        return 0.0
    volatility = float(excess.std(ddof=1))
    if volatility == 0.0:
        return 0.0
    return float(excess.mean() / volatility * np.sqrt(TRADING_DAYS))


def maximum_drawdown(daily: pd.Series) -> float:
    """Largest peak-to-trough fall in cumulative wealth, as a negative number."""
    if len(daily) == 0:
        return 0.0
    wealth = (1.0 + daily).cumprod()
    peak = wealth.cummax()
    return float((wealth / peak - 1.0).min())


def value_at_risk(daily: pd.Series, confidence: float = CONFIDENCE) -> float:
    """Historical one-day VaR as a positive loss fraction.

    Historical means the empirical quantile of observed daily returns; no
    distributional assumption is made, which matters because daily returns are
    far from normal in the tail.
    """
    if len(daily) == 0:
        return 0.0
    quantile = float(np.quantile(daily.to_numpy(), 1.0 - confidence))
    return float(-quantile)


def expected_shortfall(daily: pd.Series, confidence: float = CONFIDENCE) -> float:
    """Mean loss on the days worse than VaR, as a positive fraction."""
    if len(daily) == 0:
        return 0.0
    threshold = np.quantile(daily.to_numpy(), 1.0 - confidence)
    tail = daily[daily <= threshold]
    return float(-tail.mean())


def worst_correlation(cov: np.ndarray, rho: float = 0.9) -> np.ndarray:
    """Rebuild a covariance with every correlation set to `rho`.

    Variances are kept, so the result has the same individual volatilities and
    differs only in how the assets move together. The matrix is repaired to be
    positive definite before use; at rho=0.9 with eight assets the equicorrelated
    form is already well conditioned, but the repair keeps the function honest
    for larger rho where it would not be.
    """
    cov = np.asarray(cov, dtype="float64")
    vol = np.sqrt(np.diag(cov))
    correlation = np.full(cov.shape, rho)
    np.fill_diagonal(correlation, 1.0)
    stressed = correlation * np.outer(vol, vol)
    eigenvalues, vectors = np.linalg.eigh(stressed)
    if eigenvalues.min() <= 0:
        eigenvalues = np.clip(eigenvalues, 1e-12, None)
        stressed = vectors @ np.diag(eigenvalues) @ vectors.T
    return stressed


def stressed_value_at_risk(
    weights: np.ndarray, cov: np.ndarray, rho: float = 0.9, confidence: float = CONFIDENCE
) -> float:
    """Gaussian VaR under a correlation floor.

    A stressed covariance has no historical returns to take a quantile from, so
    the normal assumption is used here and labelled as such.
    """
    from scipy.stats import norm

    stressed = worst_correlation(cov, rho)
    weights = np.asarray(weights, dtype="float64")
    sigma = float(np.sqrt(weights @ stressed @ weights))
    return float(-norm.ppf(1.0 - confidence) * sigma)


def stress_window_loss(daily: pd.Series, start: str, end: str) -> float:
    """Cumulative return over a window, or nan if the window holds no days."""
    window = daily.loc[start:end]
    if len(window) == 0:
        return float("nan")
    return float((1.0 + window).prod() - 1.0)


@dataclass(frozen=True, slots=True)
class Metrics:
    """The numbers the report prints for one portfolio."""

    name: str
    annual_return: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float
    var_95: float
    es_95: float
    days: int


def metrics(name: str, daily: pd.Series, annual_risk_free_percent: float = 0.0) -> Metrics:
    """Every headline measure for one daily return series."""
    return Metrics(
        name=name,
        annual_return=annualised_return(daily),
        annual_volatility=annualised_volatility(daily),
        sharpe=sharpe_ratio(daily, annual_risk_free_percent),
        max_drawdown=maximum_drawdown(daily),
        var_95=value_at_risk(daily),
        es_95=expected_shortfall(daily),
        days=len(daily),
    )
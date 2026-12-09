"""Covariance estimators: a 252-day sample and Ledoit-Wolf shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

__all__ = [
    "TRADING_DAYS",
    "WINDOW",
    "annualise_covariance",
    "ledoit_wolf_covariance",
    "sample_covariance",
    "yearly_covariance",
]

WINDOW = 252
TRADING_DAYS = 252


def sample_covariance(returns: pd.DataFrame, window: int = WINDOW) -> np.ndarray:
    """Plain sample covariance, ddof=1, over exactly `window` rows.

    The caller is responsible for passing only the rows before the decision
    date; this function never looks outside the frame it is given.
    """
    if len(returns) != window:
        raise ValueError(f"expected {window} rows, received {len(returns)}")
    values = returns.to_numpy(dtype="float64")
    return np.cov(values, rowvar=False, ddof=1)


def ledoit_wolf_covariance(returns: pd.DataFrame, window: int = WINDOW) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance.

    Shrinkage pulls the sample matrix toward a scaled identity, trading bias
    for variance. With eight assets and 252 days the sample matrix is already
    well determined, so the shrinkage coefficient is normally small; the point
    of including it is to measure that rather than assume it.
    """
    if len(returns) != window:
        raise ValueError(f"expected {window} rows, received {len(returns)}")
    values = returns.to_numpy(dtype="float64")
    return LedoitWolf().fit(values).covariance_


def annualise_covariance(cov: np.ndarray) -> np.ndarray:
    """Scale a daily covariance to a yearly one."""
    return np.asarray(cov, dtype="float64") * TRADING_DAYS


def yearly_covariance(returns: pd.DataFrame, method: str = "sample") -> np.ndarray:
    """Annualised covariance by the named method."""
    if method == "sample":
        cov = sample_covariance(returns)
    elif method == "ledoit_wolf":
        cov = ledoit_wolf_covariance(returns)
    else:
        raise ValueError(f"unknown covariance method {method!r}")
    return annualise_covariance(cov)
"""Step 6: no forecast may use its own day's return.

The probe is to change one return and assert that every forecast dated at or
before it is bit-for-bit unchanged. A test that only checked "the numbers look
reasonable" would pass for a model that peeks, which is the whole failure mode
this file exists to catch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volforecast import data
from volforecast.forecasters import (
    ewma_variance,
    fit_garch,
    garch_variance,
    monthly_refit_dates,
    rolling_variance,
)

PERTURBATION = 0.5


@pytest.fixture(scope="module")
def series() -> data.PriceSeries:
    return data.load_series()


def _perturbed(returns: pd.Series, position: int) -> pd.Series:
    altered = returns.copy()
    altered.iloc[position] = altered.iloc[position] + PERTURBATION
    return altered


def _first_moved(before: pd.Series, after: pd.Series) -> pd.Timestamp | None:
    difference = (before - after).abs()
    moved = difference[difference > 0.0].index
    return moved.min() if len(moved) else None


def _assert_no_lookahead(
    builder, returns: pd.Series, position: int, label: str
) -> None:
    """Every forecast before the perturbed day must be identical."""
    before = builder(returns)
    after = builder(_perturbed(returns, position))
    moved = _first_moved(before, after)
    target = returns.index[position]
    assert moved is not None, f"{label} never reacted to the perturbation"
    message = (
        f"{label} changed a forecast dated {moved.date()}, "
        f"at or before the perturbed day {target.date()}"
    )
    assert moved > target, message


@pytest.mark.parametrize("position", [500, 3_000])
def test_rolling_forecast_ignores_its_own_day(series: data.PriceSeries, position: int) -> None:
    _assert_no_lookahead(
        lambda returns: rolling_variance(returns, 20), series.returns, position, "rolling"
    )


@pytest.mark.parametrize("position", [500, 3_000])
def test_ewma_forecast_ignores_its_own_day(series: data.PriceSeries, position: int) -> None:
    _assert_no_lookahead(
        lambda returns: ewma_variance(returns, 0.94), series.returns, position, "ewma"
    )


def test_garch_forecast_ignores_its_own_day(series: data.PriceSeries) -> None:
    """GARCH is refitted monthly, so the perturbation must not reach an earlier refit."""
    returns = series.returns.iloc[-1_400:]
    position = int(len(returns) * 0.8)
    refit_dates = monthly_refit_dates(returns.index)

    _assert_no_lookahead(
        lambda values: garch_variance(values, refit_dates),
        returns,
        position,
        "garch",
    )


def test_rolling_forecast_matches_a_hand_computation() -> None:
    """The window must be the twenty days before, not including, the forecast day."""
    rng = np.random.default_rng(11)
    returns = pd.Series(
        rng.standard_normal(40) * 0.01, index=pd.bdate_range("2021-01-04", periods=40)
    )
    forecast = rolling_variance(returns, 20)
    expected = float(np.var(returns.to_numpy()[:20], ddof=1))
    assert forecast.iloc[0] == pytest.approx(expected, rel=0, abs=1e-18)
    assert forecast.index[0] == returns.index[20]


def test_ewma_forecast_matches_a_hand_computation() -> None:
    """v[t] = lam * v[t-1] + (1 - lam) * r[t-1]^2, unrolled by hand."""
    rng = np.random.default_rng(12)
    values = rng.standard_normal(45) * 0.01
    returns = pd.Series(values, index=pd.bdate_range("2021-01-04", periods=45))
    lam = 0.94
    forecast = ewma_variance(returns, lam)

    previous = float(np.var(values[:20], ddof=1))
    expected = []
    for position in range(20, 45):
        expected.append(previous)
        previous = lam * previous + (1.0 - lam) * values[position] ** 2

    assert forecast.to_numpy() == pytest.approx(np.array(expected), rel=0, abs=1e-18)
    assert forecast.index[0] == returns.index[20]


def test_a_leaky_forecaster_would_fail_this_check() -> None:
    """Guards the guard: the assertion must reject a forecaster that peeks."""
    rng = np.random.default_rng(13)
    returns = pd.Series(
        rng.standard_normal(200) * 0.01, index=pd.bdate_range("2021-01-04", periods=200)
    )
    position = 150

    with pytest.raises(AssertionError, match="at or before the perturbed day"):
        _assert_no_lookahead(
            lambda values: values.rolling(20).var().dropna(), returns, position, "leaky"
        )


def test_garch_parameters_are_identified() -> None:
    """A GARCH fit on a long sample should be stationary and positive-definite."""
    series = data.load_series()
    fitted = fit_garch(series.returns.to_numpy()[:1_500])
    assert fitted.omega > 0.0
    assert 0.0 < fitted.alpha < 1.0
    assert 0.0 < fitted.beta < 1.0
    assert fitted.persistence < 1.0
    assert fitted.long_run_variance > 0.0

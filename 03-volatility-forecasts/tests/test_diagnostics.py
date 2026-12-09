"""Known-truth checks for the diagnostics and the loss functions.

Every statistical routine is checked against a process whose answer is known
in advance, because a test that only asserts "p < 0.05" cannot tell a working
implementation from one that is off by a constant factor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volforecast import data
from volforecast.diagnostics import (
    kurtosis,
    ljung_box,
    unit_root,
    variance_ratio,
)
from volforecast.scoring import mse, qlike, skill_score, zero_return_days


def _iid(size: int = 200_000, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.standard_normal(size) * 0.01)


def test_variance_ratio_is_one_for_a_random_walk() -> None:
    """The defining property: iid returns give a ratio of 1 at every horizon."""
    ratios = variance_ratio(_iid(), (2, 5, 10))
    for result in ratios:
        assert result.ratio == pytest.approx(1.0, abs=0.02), result
        assert result.is_one


def test_variance_ratio_detects_mean_reversion() -> None:
    """An AR(-0.1) process must show ratios below 1, shrinking with horizon."""
    rng = np.random.default_rng(8)
    size, phi = 200_000, -0.1
    shocks = rng.standard_normal(size) * 0.01
    values = np.zeros(size)
    for index in range(1, size):
        values[index] = phi * values[index - 1] + shocks[index]

    results = variance_ratio(pd.Series(values), (2, 5, 10))
    ratios = [result.ratio for result in results]
    assert all(ratio < 1.0 for ratio in ratios), ratios
    assert ratios[0] > ratios[-1], "ratio should fall as the horizon lengthens"

    # Closed form for an AR(1): VR(k) = [k + 2 * sum((k - i) * phi**i)] / k. Checking
    # against it, rather than just asserting the value is below one, would catch a
    # rescaling bug that preserves the ordering but not the level.
    for result in results:
        weighted = sum((result.horizon - i) * phi**i for i in range(1, result.horizon))
        expected = (result.horizon + 2.0 * weighted) / result.horizon
        assert result.ratio == pytest.approx(expected, abs=0.01), result


def test_ljung_box_separates_returns_from_squared_returns() -> None:
    """GARCH premis: level returns look uncorrelated while their squares do not."""
    rng = np.random.default_rng(9)
    size = 4_000
    # Build a series with genuine volatility clustering by scaling noise.
    variance = np.empty(size)
    variance[0] = 1e-4
    shocks = rng.standard_normal(size) * 0.01
    for index in range(1, size):
        variance[index] = 1e-6 + 0.09 * variance[index - 1] + 0.88 * shocks[index - 1] ** 2
    returns = pd.Series(shocks / np.std(shocks) * np.sqrt(variance))

    assert not ljung_box(returns, "returns").rejects or ljung_box(returns, "returns").p_value > 1e-6
    assert ljung_box(returns**2, "squared").p_value < 1e-6


def test_kurtosis_is_near_zero_for_normal_data() -> None:
    rng = np.random.default_rng(10)
    normal = pd.Series(rng.standard_normal(100_000))
    assert kurtosis(normal).value == pytest.approx(0.0, abs=0.05)


def test_adf_distinguishes_prices_from_returns() -> None:
    """Prices should hold a unit root and returns should not."""
    series = data.load_series()
    assert not unit_root(series.prices, "prices").rejects_unit_root
    assert unit_root(series.returns, "returns").rejects_unit_root


def test_qlike_is_zero_only_at_a_perfect_forecast() -> None:
    variance = np.array([1.0, 2.0, 3.0, 0.5])
    assert qlike(variance, variance) == pytest.approx(0.0, abs=1e-15)
    assert qlike(variance, variance * 2.0) > 0.0
    assert qlike(variance, variance * 0.5) > 0.0


def test_qlike_punishes_under_forecasting_more_than_over_forecasting() -> None:
    """QLIKE is asymmetric: a missed spike costs more than a false alarm."""
    realised = np.full(50, 1.0)
    under = qlike(np.full(50, 0.5), realised)
    over = qlike(np.full(50, 2.0), realised)
    assert under > over


def test_zero_returns_are_excluded_from_qlike_without_hiding() -> None:
    realised = np.array([1.0, 0.0, 2.0])
    forecast = np.array([1.0, 1.0, 2.0])
    assert zero_return_days(realised) == 1
    # The zero day is skipped, so the remaining exact matches give zero loss.
    assert qlike(forecast, realised) == pytest.approx(0.0, abs=1e-15)


def test_mse_is_minimised_by_the_mean_of_the_proxy() -> None:
    realised = np.array([1.0, 2.0, 3.0, 4.0])
    assert mse(np.full(4, realised.mean()), realised) < mse(np.full(4, 2.0), realised)


def test_skill_score_signs_are_right() -> None:
    assert skill_score(0.5, 1.0) == pytest.approx(0.5)
    assert skill_score(1.0, 1.0) == pytest.approx(0.0)
    assert skill_score(2.0, 1.0) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        skill_score(1.0, 0.0)

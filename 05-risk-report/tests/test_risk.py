"""Tests for the panel, the optimisers, the measures and the two checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskreport import audit, backtest, covariance, metrics, portfolios


def toy_prices(periods: int = 900, tickers: int = 4, seed: int = 11) -> pd.DataFrame:
    """A reproducible price panel long enough for 252-day windows."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2006-01-02", periods=periods)
    steps = rng.normal(0.0003, 0.01, size=(periods, tickers))
    prices = 100.0 * np.exp(np.cumsum(steps, axis=0))
    return pd.DataFrame(prices, index=index, columns=[f"T{i}" for i in range(tickers)])


def diagonal_cov(vols: list[float]) -> np.ndarray:
    return np.diag(np.square(vols))


def test_sample_covariance_requires_the_full_window():
    prices = toy_prices()
    returns = prices.pct_change().dropna()
    with pytest.raises(ValueError):
        covariance.sample_covariance(returns.tail(100))
    matrix = covariance.sample_covariance(returns.tail(252))
    assert matrix.shape == (4, 4)
    assert np.allclose(matrix, matrix.T)


def test_ledoit_wolf_shrinks_towards_equal_variance():
    prices = toy_prices()
    returns = prices.pct_change().dropna().tail(252)
    sample = covariance.sample_covariance(returns)
    shrunk = covariance.ledoit_wolf_covariance(returns)
    spread = np.diag(sample).std() / np.diag(sample).mean()
    shrunk_spread = np.diag(shrunk).std() / np.diag(shrunk).mean()
    assert shrunk_spread < spread
    assert np.allclose(np.diag(shrunk), np.diag(sample), rtol=0.9, atol=0.0)


def test_equal_weight_sums_to_one_and_is_long_only():
    weights = portfolios.equal_weight(8)
    assert weights.shape == (8,)
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0.0)
    assert np.allclose(weights, 0.125)


def test_minimum_variance_beats_equal_weight_on_a_diagonal_matrix():
    cov = diagonal_cov([0.20, 0.10, 0.05, 0.30])
    weights = portfolios.minimum_variance(cov)
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= -1e-12)
    assert np.argmax(weights) == 2
    assert weights @ cov @ weights < np.ones(4) / 4 @ cov @ (np.ones(4) / 4)


def test_minimum_variance_is_long_only_on_a_singular_matrix():
    correlated = np.array([[0.04, 0.0396], [0.0396, 0.04]])
    weights = portfolios.minimum_variance(correlated)
    assert np.all(weights >= -1e-12)
    assert np.isclose(weights.sum(), 1.0)


def test_risk_contributions_sum_to_portfolio_volatility():
    rng = np.random.default_rng(3)
    values = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
    cov = np.cov(values, rowvar=False)
    weights = portfolios.equal_weight(5)
    contributions = portfolios.risk_contributions(weights, cov)
    assert np.isclose(contributions.sum(), np.sqrt(weights @ cov @ weights))


def test_risk_parity_gives_every_asset_an_equal_share():
    rng = np.random.default_rng(5)
    values = rng.normal(size=(300, 8)) * np.linspace(0.5, 2.0, 8)
    cov = np.cov(values, rowvar=False)
    weights = portfolios.risk_parity(cov)
    contributions = portfolios.risk_contributions(weights, cov)
    shares = contributions / contributions.sum()
    assert np.allclose(shares, 1.0 / 8, atol=1e-6)
    assert np.all(weights >= 0.0)
    assert np.isclose(weights.sum(), 1.0)


def test_risk_parity_does_not_collapse_to_equal_weight_on_unequal_volatility():
    cov = diagonal_cov([0.30, 0.20, 0.05, 0.10])
    weights = portfolios.risk_parity(cov)
    contributions = portfolios.risk_contributions(weights, cov)
    shares = contributions / contributions.sum()
    assert np.allclose(shares, 0.25, atol=1e-6)
    assert np.allclose(weights, 0.25 / np.array([0.30, 0.20, 0.05, 0.10]) / (0.25 / np.array([0.30, 0.20, 0.05, 0.10])).sum())


def test_risk_parity_on_the_correlation_matrix_is_not_risk_parity():
    """The rescaling that looks tempting solves a different problem."""
    rng = np.random.default_rng(9)
    values = rng.normal(size=(400, 4)) * np.array([1.0, 0.2, 0.5, 1.5])
    cov = np.cov(values, rowvar=False)
    vol = np.sqrt(np.diag(cov))
    correlation = cov / np.outer(vol, vol)
    weights = portfolios.risk_parity(correlation)
    contributions = portfolios.risk_contributions(weights, cov)
    shares = contributions / contributions.sum()
    assert np.abs(shares - 0.25).max() > 0.02


def test_stressed_covariance_keeps_volatility_and_sets_correlation():
    rng = np.random.default_rng(13)
    values = rng.normal(size=(300, 4))
    cov = np.cov(values, rowvar=False)
    stressed = metrics.worst_correlation(cov, 0.9)
    vol = np.sqrt(np.diag(cov))
    implied = stressed / np.outer(vol, vol)
    off_diagonal = implied[~np.eye(4, dtype=bool)]
    assert np.allclose(off_diagonal, 0.9)
    assert np.allclose(np.diag(stressed), np.diag(cov))
    assert np.all(np.linalg.eigvalsh(stressed) > 0)


def test_stress_makes_a_well_diversified_book_riskier():
    cov = diagonal_cov([0.20, 0.20, 0.20, 0.20])
    weights = portfolios.equal_weight(4)
    plain = float(np.sqrt(weights @ cov @ weights))
    stressed = metrics.stressed_value_at_risk(weights, cov, rho=0.9, confidence=0.95)
    assert stressed > plain * 0.95


def test_metrics_have_the_expected_orderings():
    rng = np.random.default_rng(17)
    daily = pd.Series(rng.normal(0.0004, 0.011, 1200))
    measured = metrics.metrics("x", daily)
    assert measured.var_95 > 0
    assert measured.es_95 > measured.var_95
    assert measured.max_drawdown < 0
    assert measured.annual_volatility > 0


def test_expected_shortfall_uses_only_the_tail():
    daily = pd.Series([-0.10, -0.05, -0.01, 0.0, 0.01, 0.02, -0.02, 0.03, 0.04, -0.03])
    var = metrics.value_at_risk(daily, 0.9)
    es = metrics.expected_shortfall(daily, 0.9)
    assert es >= var
    assert np.isclose(es, 0.10)


def test_sharpe_treats_the_rate_as_an_annual_percentage():
    rng = np.random.default_rng(19)
    daily = pd.Series(rng.normal(0.0005, 0.01, 1000))
    zero = metrics.sharpe_ratio(daily, 0.0)
    five = metrics.sharpe_ratio(daily, 5.0)
    assert five < zero
    shift = daily - 5.0 / 100.0 / metrics.TRADING_DAYS
    assert np.isclose(five, shift.mean() / shift.std(ddof=1) * np.sqrt(metrics.TRADING_DAYS))


def test_weights_are_rebuilt_from_earlier_prices_only():
    """The acceptance check: truncating the data must not change any weight."""
    prices = toy_prices()
    report = audit.lookahead_check(prices, sample=6)
    assert report.compared > 0
    assert report.mismatches == 0
    assert report.is_sound


def test_lookahead_check_catches_a_leaked_window(monkeypatch):
    """The same check must fail when the decision day is included."""
    original = backtest._window_before

    def leaky(returns: pd.DataFrame, stamp: pd.Timestamp, window: int) -> pd.DataFrame:
        history = returns.loc[:stamp]
        return history.dropna().iloc[-window:]

    monkeypatch.setattr(backtest, "_window_before", leaky)
    prices = toy_prices()
    report = audit.lookahead_check(prices, sample=6)
    assert report.mismatches > 0
    assert not report.is_sound
    monkeypatch.setattr(backtest, "_window_before", original)


def test_risk_parity_shares_stay_within_one_point_every_month():
    """The acceptance check on the real panel, if the cache is present."""
    data = pytest.importorskip("riskreport.data")
    try:
        prices = data.load_prices()
    except data.DataError:
        pytest.skip("price cache not available")
    books = backtest.weight_history(prices)
    report = audit.risk_parity_report(prices, books["risk_parity"])
    assert report.months > 100
    assert np.isclose(report.target, 0.125)
    assert report.worst_deviation <= 0.01
    assert report.is_sound


def test_risk_parity_check_rejects_equal_weight():
    """A portfolio that is not risk parity must not pass the same check."""
    data = pytest.importorskip("riskreport.data")
    try:
        prices = data.load_prices()
    except data.DataError:
        pytest.skip("price cache not available")
    books = backtest.weight_history(prices)
    report = audit.risk_parity_report(prices, books["equal_weight"])
    assert report.worst_deviation > 0.01
    assert not report.is_sound

def test_risk_parity_ignores_a_pessimistic_solver_status():
    """A near-diagonal matrix makes the first start already optimal.

    L-BFGS-B cannot improve on it, fails to meet ftol, and reports ABNORMAL.
    Trusting that flag rejected a correct answer on Linux while the weights
    were accurate to machine precision, so the shares are what decide.
    """
    rng = np.random.default_rng(0)
    values = rng.normal(size=(400, 4)) * np.array([1.0, 0.2, 0.5, 1.5])
    cov = np.cov(values, rowvar=False)
    vol = np.sqrt(np.diag(cov))
    correlation = cov / np.outer(vol, vol)

    weights = portfolios.risk_parity(correlation)
    contributions = portfolios.risk_contributions(weights, correlation)
    shares = contributions / contributions.sum()

    assert np.allclose(shares, 0.25, atol=1e-6)
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0.0)
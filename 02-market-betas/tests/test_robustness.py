"""Robust covariance, rolling evaluation, and interval coverage.

Each robust estimator is checked against statsmodels on the real data, not just
for plausibility, because a sandwich estimator that is subtly wrong still
produces believable-looking numbers.
"""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from market_betas import data
from market_betas.analysis import out_of_sample_comparison, rolling_out_of_sample
from market_betas.coverage import coverage_study
from market_betas.regression import (
    default_lags,
    fit_ols,
    hc_covariance,
    newey_west_covariance,
    robust_standard_errors,
    single_factor_design,
)

ROBUST_TOLERANCE = 1e-12


@pytest.fixture(scope="module")
def market_design(pinned_dataset):
    return single_factor_design(pinned_dataset.factors["Mkt-RF"].to_numpy())


@pytest.fixture(scope="module")
def pinned_dataset():
    return data.load_dataset()


@pytest.mark.parametrize("variant", ["HC1", "HC3"])
def test_hc_covariance_matches_statsmodels(pinned_dataset, market_design, variant) -> None:
    attribute = {"HC1": "cov_HC1", "HC3": "cov_HC3"}[variant]
    for ticker in pinned_dataset.tickers:
        response = pinned_dataset.excess_returns[ticker].to_numpy()
        fit = fit_ols(market_design, response)
        reference = sm.OLS(response, market_design).fit()
        np.testing.assert_allclose(
            hc_covariance(market_design, fit.residuals, variant),
            getattr(reference, attribute),
            rtol=ROBUST_TOLERANCE,
            atol=ROBUST_TOLERANCE,
        )


def test_newey_west_matches_statsmodels(pinned_dataset, market_design) -> None:
    for ticker in pinned_dataset.tickers:
        response = pinned_dataset.excess_returns[ticker].to_numpy()
        fit = fit_ols(market_design, response)
        lags = default_lags(len(response))
        reference = sm.OLS(response, market_design).fit()
        expected = reference.get_robustcov_results("HAC", maxlags=lags).cov_params()
        np.testing.assert_allclose(
            newey_west_covariance(market_design, fit.residuals, lags),
            expected,
            rtol=ROBUST_TOLERANCE,
            atol=ROBUST_TOLERANCE,
        )


def test_robust_errors_leave_coefficients_untouched(pinned_dataset, market_design) -> None:
    """A sandwich estimator changes the standard errors and nothing else."""
    response = pinned_dataset.excess_returns["AAPL"].to_numpy()
    fit = fit_ols(market_design, response)
    errors = robust_standard_errors(market_design, fit.residuals, "HC3")
    assert errors.shape == fit.standard_errors.shape
    assert np.all(errors > 0.0)
    assert fit.beta == fit.coefficients[1]


def test_robust_errors_match_under_homoscedasticity() -> None:
    """With constant noise the robust and classical errors must nearly agree."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal(400)
    design = single_factor_design(x)
    response = 0.5 + 1.2 * x + rng.standard_normal(400)
    fit = fit_ols(design, response)
    hc1 = robust_standard_errors(design, fit.residuals, "HC1")
    ratio = hc1[1] / fit.beta_standard_error
    assert 0.9 < ratio < 1.1


def test_unknown_covariance_method_is_rejected(market_design) -> None:
    with pytest.raises(ValueError, match="unknown method"):
        robust_standard_errors(market_design, np.ones(market_design.shape[0]), "HC9")


def test_hac_rejects_impossible_lag(pinned_dataset, market_design) -> None:
    response = pinned_dataset.excess_returns["KO"].to_numpy()
    fit = fit_ols(market_design, response)
    with pytest.raises(ValueError, match="lags must lie"):
        newey_west_covariance(market_design, fit.residuals, len(response))


def test_rolling_agrees_with_the_single_split_at_one_window(pinned_dataset) -> None:
    """A rolling run with one window must reproduce the plain split exactly."""
    months = len(pinned_dataset.months)
    holdout = 24
    train = months - holdout

    single = out_of_sample_comparison(pinned_dataset, holdout)
    rolling = rolling_out_of_sample(pinned_dataset, train, holdout, holdout)
    assert len(rolling) == len(single)

    by_ticker = {row.ticker: row for row in rolling}
    for row in single:
        assert by_ticker[row.ticker].mean_gain == pytest.approx(
            row.out_of_sample_gain, abs=1e-12
        )
        assert by_ticker[row.ticker].windows == 1


def test_rolling_rejects_a_window_longer_than_the_sample(pinned_dataset) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        rolling_out_of_sample(pinned_dataset, train_months=200, holdout_months=200)


def test_coverage_is_near_nominal_under_normal_errors() -> None:
    rng = np.random.default_rng(3)
    market = rng.standard_normal(240)
    results = coverage_study(
        market, replications=400, bootstrap_draws=600, noise="normal", seed=17
    )
    classical = next(row for row in results if row.method == "classical t")
    assert 0.90 < classical.coverage < 0.99


def test_coverage_result_reports_its_own_precision() -> None:
    rng = np.random.default_rng(4)
    market = rng.standard_normal(180)
    results = coverage_study(
        market, replications=200, bootstrap_draws=300, noise="normal", seed=5
    )
    for row in results:
        assert row.replications == 200
        assert 0.0 < row.coverage < 1.0
        assert row.standard_error > 0.0


"""Tests that the NumPy engine agrees with statsmodels.

The acceptance criterion asks for six decimal places. The tolerance here is
far tighter, because a genuine disagreement between two implementations of the
same algebra shows up at machine precision, not at six decimals. Setting the
bar at six decimals would hide a defect of order 1e-6 that is real but small.

Data is generated once per session so the network is touched at most once and
every test judges the same months.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from market_betas import data
from market_betas.regression import fit_ols, single_factor_design, three_factor_design

PARITY_TOLERANCE = 1e-12


@pytest.fixture(scope="session")
def dataset() -> data.Dataset:
    """Factors and returns pulled once and shared by every test."""
    return data.load_dataset(
        factor_text=data.fetch_french_factors(),
        panel=data.fetch_prices(),
    )


def test_dataset_spans_expected_window(dataset: data.Dataset) -> None:
    assert len(dataset.months) == 249
    assert dataset.months[0] == pd.Timestamp("2006-02-28")
    assert dataset.months[-1] == pd.Timestamp("2026-10-31")
    assert dataset.tickers == data.TICKERS
    assert not dataset.returns.isna().to_numpy().any()


def test_factors_are_decimal_not_percent(dataset: data.Dataset) -> None:
    # A monthly market move above 50% would be a percent/decimal mix-up.
    assert dataset.factors["Mkt-RF"].abs().max() < 0.5
    assert dataset.factors["RF"].abs().max() < 0.05


@pytest.mark.parametrize("ticker", data.TICKERS)
def test_single_factor_matches_statsmodels(dataset: data.Dataset, ticker: str) -> None:
    market = dataset.factors["Mkt-RF"].to_numpy()
    response = dataset.excess_returns[ticker].to_numpy()

    fit = fit_ols(single_factor_design(market), response)
    reference = sm.OLS(response, sm.add_constant(market)).fit()

    assert fit.beta == pytest.approx(reference.params[1], abs=PARITY_TOLERANCE)
    assert fit.beta_standard_error == pytest.approx(reference.bse[1], abs=PARITY_TOLERANCE)
    assert fit.alpha == pytest.approx(reference.params[0], abs=PARITY_TOLERANCE)
    assert fit.r_squared == pytest.approx(reference.rsquared, abs=PARITY_TOLERANCE)
    assert fit.adjusted_r_squared == pytest.approx(reference.rsquared_adj, abs=PARITY_TOLERANCE)
    assert fit.alpha_p_value == pytest.approx(reference.pvalues[0], abs=PARITY_TOLERANCE)
    assert fit.residual_std_error == pytest.approx(np.sqrt(reference.mse_resid), abs=PARITY_TOLERANCE)


@pytest.mark.parametrize("ticker", data.TICKERS)
def test_three_factor_matches_statsmodels(dataset: data.Dataset, ticker: str) -> None:
    factors = dataset.factors
    design = three_factor_design(
        factors["Mkt-RF"].to_numpy(),
        factors["SMB"].to_numpy(),
        factors["HML"].to_numpy(),
    )
    response = dataset.excess_returns[ticker].to_numpy()

    fit = fit_ols(design, response)
    reference = sm.OLS(response, design).fit()

    assert fit.coefficients == pytest.approx(reference.params, abs=PARITY_TOLERANCE)
    assert fit.standard_errors == pytest.approx(reference.bse, abs=PARITY_TOLERANCE)
    assert fit.r_squared == pytest.approx(reference.rsquared, abs=PARITY_TOLERANCE)


def test_numpy_betas_match_statsmodels_to_six_decimals(dataset: data.Dataset) -> None:
    """The acceptance criterion, stated as its own test."""
    market = dataset.factors["Mkt-RF"].to_numpy()
    checked = 0
    for ticker in dataset.tickers:
        response = dataset.excess_returns[ticker].to_numpy()
        ours = fit_ols(single_factor_design(market), response).beta
        theirs = sm.OLS(response, sm.add_constant(market)).fit().params[1]
        assert round(ours, 6) == round(theirs, 6), ticker
        checked += 1
    assert checked == 10


def test_parity_survives_a_permutation(dataset: data.Dataset) -> None:
    """Agreement on one sample could be luck; break the ordering and retest."""
    rng = np.random.default_rng(99)
    market = rng.permutation(dataset.factors["Mkt-RF"].to_numpy())
    response = dataset.excess_returns["AAPL"].to_numpy()

    fit = fit_ols(single_factor_design(market), response)
    reference = sm.OLS(response, sm.add_constant(market)).fit()

    assert fit.beta == pytest.approx(reference.params[1], abs=PARITY_TOLERANCE)
    assert fit.r_squared == pytest.approx(reference.rsquared, abs=PARITY_TOLERANCE)


def test_slope_is_invariant_to_adding_a_constant_to_response(dataset: data.Dataset) -> None:
    """A shift of the intercept must not move the slope; a permuted design would."""
    market = dataset.factors["Mkt-RF"].to_numpy()
    response = dataset.excess_returns["KO"].to_numpy()

    base = fit_ols(single_factor_design(market), response)
    shifted = fit_ols(single_factor_design(market), response + 5.0)

    assert shifted.beta == pytest.approx(base.beta, abs=PARITY_TOLERANCE)
    assert shifted.alpha - base.alpha == pytest.approx(5.0, abs=PARITY_TOLERANCE)


def test_answer_changes_if_factors_are_left_in_percent(dataset: data.Dataset) -> None:
    """Guards the percent/decimal bug: it must be visibly wrong, not subtle."""
    market = dataset.factors["Mkt-RF"].to_numpy()
    response = dataset.excess_returns["AAPL"].to_numpy()

    correct = fit_ols(single_factor_design(market), response).beta
    percent_scale = fit_ols(single_factor_design(market * 100.0), response).beta

    assert percent_scale == pytest.approx(correct / 100.0, rel=1e-12)

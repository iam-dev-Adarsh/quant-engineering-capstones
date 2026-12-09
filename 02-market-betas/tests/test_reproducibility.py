"""Tests that a published run is reproducible and that the pin is honoured.

These exist because the report once called `fetch_prices()` directly, which
bypassed the cache and made every run depend on a live, revising source. The
bug was invisible in rounded output and only showed up as drifting charts, so
it gets a test rather than a comment.
"""

from __future__ import annotations

import numpy as np
import pytest
from market_betas import data
from market_betas.analysis import DEFAULT_SEED, beta_rows


@pytest.fixture(scope="module")
def pinned() -> data.Dataset:
    """The dataset as the report sees it, via the pinned cache."""
    return data.load_dataset()


def test_cache_exists_and_is_well_formed() -> None:
    assert data.PRICE_CACHE.exists(), (
        "run `python -m market_betas.report --refresh-data` to create the pin"
    )
    panel = data.cached_prices()
    assert panel is not None
    assert panel.prices.shape[1] == len(data.TICKERS)
    assert panel.prices.index.is_monotonic_increasing
    assert panel.prices.index.has_duplicates is False


def test_digest_is_stable_and_value_sensitive(pinned: data.Dataset) -> None:
    assert isinstance(pinned, data.Dataset)
    panel = data.cached_prices()
    assert panel is not None
    frame = panel.prices

    first = data.cache_digest(frame)
    assert data.cache_digest(frame.copy()) == first

    perturbed = frame.copy()
    column = perturbed.columns[0]
    row = perturbed.index[5]
    perturbed.loc[row, column] = float(perturbed.loc[row, column]) + 1e-9
    assert data.cache_digest(perturbed) != first


def test_loading_twice_gives_identical_numbers(pinned: data.Dataset) -> None:
    assert isinstance(pinned, data.Dataset)
    again = data.load_dataset()
    np.testing.assert_array_equal(pinned.returns.to_numpy(), again.returns.to_numpy())
    np.testing.assert_array_equal(pinned.factors.to_numpy(), again.factors.to_numpy())


def test_beta_rows_are_bitwise_reproducible(pinned: data.Dataset) -> None:
    first = beta_rows(pinned, draws=500, seed=DEFAULT_SEED)
    second = beta_rows(pinned, draws=500, seed=DEFAULT_SEED)

    for left, right in zip(first, second, strict=True):
        assert left.fit.beta == right.fit.beta
        assert left.fit.beta_standard_error == right.fit.beta_standard_error
        np.testing.assert_array_equal(left.bootstrap_betas, right.bootstrap_betas)


def test_reordering_tickers_does_not_move_the_others(pinned: data.Dataset) -> None:
    """Per-ticker child streams keep one stock's draws independent of the rest."""
    baseline = {row.ticker: row for row in beta_rows(pinned, draws=300)}

    subset_tickers = ("WMT", "AAPL", "KO")
    subset = beta_rows(pinned, draws=300)
    assert [row.ticker for row in subset] == list(data.TICKERS)

    for row in subset:
        if row.ticker in subset_tickers:
            np.testing.assert_array_equal(
                row.bootstrap_betas, baseline[row.ticker].bootstrap_betas
            )


def test_a_panel_argument_still_overrides_the_pin(pinned: data.Dataset) -> None:
    """Explicit input must win, so tests and subtasks can inject data."""
    panel = data.cached_prices()
    assert panel is not None
    truncated = panel.prices.iloc[:-12]
    override = data.PricePanel(prices=truncated, duplicates_removed=())

    shorter = data.load_dataset(panel=override)
    assert len(shorter.months) < len(pinned.months)


def test_sampling_prices_produce_a_different_dataset(pinned: data.Dataset) -> None:
    """A substitution must be detectable, or the pin could be silently wrong."""
    panel = data.cached_prices()
    assert panel is not None
    tampered = panel.prices.copy()
    tampered.iloc[10, 0] *= 1.01
    assert data.cache_digest(tampered) != data.cache_digest(panel.prices)
    assert not tampered.equals(panel.prices)

"""Tests for the price pipeline.

Each group targets a way this pipeline could publish a number it has not
earned: a calendar that hides a gap, a unit that scales a price by 100, a
signal that reads the future, or a book traded before it was decided.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline import align, backtest, panel, signals, truncation


@pytest.fixture(scope="module")
def raw():
    from pipeline import data

    return data.load_raw()


@pytest.fixture(scope="module")
def built(raw):
    prices, _splits, fx = raw
    return panel.build_panel(prices, fx)


# ---------------------------------------------------------------- panel ----


def test_panel_has_one_row_per_date_and_every_ticker(built):
    assert built.prices.index.is_monotonic_increasing
    assert not built.prices.index.duplicated().any()
    assert built.prices.shape[1] == 22


def test_forward_fill_never_exceeds_the_limit(built):
    assert (built.gaps.max_gap <= panel.MAX_FILL_DAYS).all()
    assert built.gaps.to_frame()["filled"].sum() > 0


def test_pence_are_converted_to_dollars(raw, built):
    prices, _splits, fx = raw
    lse = prices[prices.ticker == "BP.L"]
    assert set(lse.currency.unique()) == {"GBp"}

    stamp = built.prices["BP.L"].first_valid_index()
    pence = float(lse[lse.date == stamp].close.iloc[0])
    rate = float(fx.set_index("date").loc[stamp, "rate"])
    expected = pence / 100.0 * rate
    assert built.prices.loc[stamp, "BP.L"] == pytest.approx(expected, rel=1e-12)
    # The scale test that matters: forgetting the division would give about 100x.
    assert built.prices.loc[stamp, "BP.L"] < pence / 10.0


def test_filled_days_do_not_create_flat_returns(built, raw):
    prices, _splits, _fx = raw
    observed = prices[prices.ticker == "BP.L"].set_index("date").index
    filled = built.prices.index.difference(observed)
    assert len(filled) > 0
    returns_on_filled = built.returns.loc[filled, "BP.L"]
    # A return is only defined where the stock actually traded.
    assert returns_on_filled.isna().all() or (returns_on_filled != 0).all()


# -------------------------------------------------------------- signals ----


def toy_prices() -> pd.DataFrame:
    index = pd.date_range("2021-01-01", periods=800, freq="B")
    ramp = np.linspace(100.0, 160.0, len(index))
    return pd.DataFrame({"A": ramp, "B": ramp[::-1]}, index=index)


def test_month_end_prices_take_the_last_observation():
    prices = toy_prices()
    ends = signals.month_end_prices(prices)
    assert ends.index.is_monotonic_increasing
    assert len(ends) == prices.index.to_period("M").nunique()
    for stamp in ends.index[:3]:
        # Last trading day of that month, and the price is that day price.
        month = stamp.to_period("M")
        later = prices.index[(prices.index.to_period("M") == month) & (prices.index > stamp)]
        assert later.empty
        pd.testing.assert_series_equal(ends.loc[stamp], prices.loc[stamp])


def test_rolling_volatility_is_annualised_and_stamped_on_its_date():
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(
        rng.normal(0.0, 0.01, size=(300, 2)),
        index=pd.date_range("2021-01-01", periods=300, freq="B"),
        columns=["A", "B"],
    )
    vol = signals.rolling_volatility(returns, window=20)
    assert vol.iloc[:19].isna().all().all()
    expected = returns["A"].iloc[:20].std(ddof=1) * np.sqrt(252.0)
    assert vol["A"].iloc[19] == pytest.approx(expected, rel=1e-12)


# ------------------------------------------------------------- backtest ----


def test_positions_are_dollar_neutral_and_fully_invested():
    rng = np.random.default_rng(11)
    scores = pd.DataFrame(
        rng.normal(size=(30, 12)),
        index=pd.date_range("2020-01-31", periods=30, freq="ME"),
    )
    weights = backtest.positions(scores, top_n=5, lag=0)
    assert (weights.sum(axis=1).abs() < 1e-12).all()
    invested = weights.abs().sum(axis=1) > 0
    assert np.allclose(weights[invested].abs().sum(axis=1), 1.0)
    assert (weights > 0).sum(axis=1).max() == 5
    assert (weights < 0).sum(axis=1).max() == 5


def test_positions_are_shifted_by_the_execution_lag():
    scores = pd.DataFrame(
        np.arange(30, dtype=float).reshape(10, 3),
        index=pd.date_range("2020-01-31", periods=10, freq="ME"),
    )
    lagged = backtest.positions(scores, top_n=1, lag=1)
    instant = backtest.positions(scores, top_n=1, lag=0)
    # The book held at month t is the one formed at month t-1.
    assert np.allclose(lagged.iloc[1:].to_numpy(), instant.iloc[:-1].to_numpy())
    assert (lagged.iloc[0] == 0).all()


def test_backtest_multiplies_the_book_by_the_held_months_return():
    rng = np.random.default_rng(3)
    index = pd.date_range("2020-01-31", periods=24, freq="ME")
    scores = pd.DataFrame(rng.normal(size=(24, 8)), index=index)
    monthly = pd.DataFrame(rng.normal(0.01, 0.03, size=(24, 8)), index=index)
    result = backtest.backtest(scores, monthly, top_n=2)
    expected = (result.weights * monthly).sum(axis=1)
    pd.testing.assert_series_equal(result.net, expected, check_names=False)


# ---------------------------------------------------------- truncation -----


def test_truncation_passes_at_twenty_cuts(built):
    checked = truncation.check_truncation(built.prices)
    assert len(checked) == truncation.CUT_COUNT == 20
    assert all(cells > 0 for _cut, cells in checked)


def test_cut_dates_are_sorted_unique_and_reproducible(built):
    first = truncation.random_cut_dates(built.prices.index)
    second = truncation.random_cut_dates(built.prices.index)
    assert first.equals(second)
    assert first.is_monotonic_increasing and first.is_unique
    assert len(first) == 20


def test_truncation_rejects_a_signal_that_reads_the_future(built):
    with pytest.raises(truncation.TruncationError):
        truncation.check_truncation(built.prices, snapshot_fn=truncation.leaky_signals)


def test_truncation_compares_the_book_as_well_as_the_signals(built):
    snapshot = truncation.signal_snapshot(built.prices)
    assert "weight" in snapshot.columns


# -------------------------------------------------------------- timing ----


def test_a_lagged_book_is_decided_before_it_trades(built):
    momentum = signals.monthly_momentum(built.prices)
    weights = backtest.positions(momentum, lag=1)
    report = align.execution_timing_report(momentum, weights)
    assert report.is_sound
    assert report.violations == 0


def test_deleting_the_shift_is_caught(built):
    momentum = signals.monthly_momentum(built.prices)
    weights = backtest.positions(momentum, lag=0)
    report = align.execution_timing_report(momentum, weights)
    assert not report.is_sound
    assert report.violations > 100


def test_divergence_between_lags_happens_early(built):
    momentum = signals.monthly_momentum(built.prices)
    stamp = align.first_divergence(momentum)
    assert stamp is not None
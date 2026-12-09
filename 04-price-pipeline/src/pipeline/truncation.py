"""Truncation test: no signal may change when the future is deleted.

The test rebuilds every signal from data cut at an arbitrary date and asserts
that the value stamped on any month end at or before the cut is bit-for-bit
unchanged. A pipeline that peeks fails here even when its output looks sane,
because peeking only alters the values it should not have seen.

A passing truncation test proves nothing unless it can fail, so the suite also
runs it against a deliberately leaky pipeline and requires a failure.

Scope, stated plainly because it is easy to overclaim: truncation catches a
signal that consumes data from after its own date. It does not catch a
*correct* signal that is traded at the moment it is formed, because deleting
the shift leaves every value up to the cut untouched and only drops the
forward return. That second fault is a timing fault, covered by the execution
lag check in `pipeline.align`. One test cannot honestly claim both.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import backtest, signals

__all__ = [
    "CUT_COUNT",
    "SEED",
    "TruncationError",
    "check_truncation",
    "leaky_signals",
    "random_cut_dates",
    "signal_snapshot",
]

CUT_COUNT = 20
SEED = 20240617


def signal_snapshot(prices: pd.DataFrame, lag: int = backtest.EXECUTION_LAG) -> pd.DataFrame:
    """Every signal this pipeline trades on, indexed by month end.

    The book is included on purpose. Momentum, monthly return and volatility
    are all computed from prices alone, so deleting the execution shift leaves
    them untouched; a test that checked only those would pass on a pipeline
    that trades the same month it signals. The lagged weights are the one
    quantity that encodes the shift, so they have to be compared too.
    """
    returns = prices.pct_change(fill_method=None)
    momentum = signals.monthly_momentum(prices)
    monthly = signals.monthly_returns(prices)
    vol = signals.month_end_prices(signals.rolling_volatility(returns))
    book = backtest.positions(momentum, lag=lag)

    return pd.concat(
        {
            "momentum": momentum.stack(future_stack=True),
            "monthly_return": monthly.stack(future_stack=True),
            "volatility": vol.stack(future_stack=True),
            "weight": book.stack(future_stack=True),
        },
        axis=1,
    )


def leaky_signals(prices: pd.DataFrame) -> pd.DataFrame:
    """Momentum computed with a forward window: the mistake under test.

    This uses the *next* month return as part of the signal. It is here purely
    as a negative control: if the truncation test passes on this, the test is
    broken and every other result it endorses is worthless.
    """
    momentum = signals.monthly_momentum(prices)
    future = signals.monthly_returns(prices).shift(-1)
    leaked = momentum + future
    return pd.concat(
        {
            "momentum": leaked.stack(future_stack=True),
        },
        axis=1,
    )


def random_cut_dates(index: pd.DatetimeIndex, count: int = CUT_COUNT, seed: int = SEED) -> pd.DatetimeIndex:
    """Cut dates drawn from the interior of the sample, sorted, seeded.

    The first and last 15% are excluded: a cut before the warm-up ends compares
    empty frames, and a cut at the very end compares nothing at all.
    """
    if len(index) < 10:
        raise ValueError("not enough dates to cut")
    low = int(len(index) * 0.15)
    high = int(len(index) * 0.85)
    rng = np.random.default_rng(seed)
    positions = np.sort(rng.choice(np.arange(low, high), size=count, replace=False))
    return index[positions]


class TruncationError(RuntimeError):
    """Raised when a signal changed after the future was deleted."""


def check_truncation(
    prices: pd.DataFrame,
    snapshot_fn=signal_snapshot,
    count: int = CUT_COUNT,
    seed: int = SEED,
    tolerance: float = 0.0,
) -> list[tuple[pd.Timestamp, int]]:
    """Compare each truncated rebuild against the full-sample signals.

    Returns the cut dates and how many cells were compared at each. Raises
    TruncationError naming the first offending cell if any signal moved.
    """
    full = snapshot_fn(prices)
    free_index = full.index.get_level_values(0)
    cuts = random_cut_dates(prices.index, count=count, seed=seed)

    checked: list[tuple[pd.Timestamp, int]] = []
    for cut in cuts:
        truncated = snapshot_fn(prices.loc[:cut])
        keep = free_index <= cut
        expected = full.loc[keep]
        observed = truncated.reindex(index=expected.index, columns=expected.columns)

        if expected.empty:
            checked.append((cut, 0))
            continue

        difference = (observed - expected).abs()
        both_missing = observed.isna() & expected.isna()
        moved = difference.gt(tolerance) & ~both_missing
        # A value present in one and missing in the other is also a change.
        appeared = observed.notna() & expected.isna()
        vanished = observed.isna() & expected.notna()
        bad = moved | appeared | vanished

        if bool(bad.to_numpy().any()):
            row, column = np.argwhere(bad.to_numpy())[0]
            stamp = expected.index[row]
            raise TruncationError(
                f"signal changed after truncating at {cut.date()}: "
                f"{expected.columns[column]} at {stamp} was "
                f"{expected.iloc[row, column]!r}, rebuilt as {observed.iloc[row, column]!r}"
            )
        checked.append((cut, int(expected.size)))

    return checked
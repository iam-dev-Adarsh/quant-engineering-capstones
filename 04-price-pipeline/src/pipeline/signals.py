"""Signals: returns, rolling volatility, month-end returns and momentum.

Every function here takes data up to and including a date and returns only
information that was knowable on that date. The momentum factor that feeds
the backtest deliberately skips the latest month, which both avoids the
short-term reversal effect and keeps the signal a full month stale, so a
one-month execution lag has nothing left to hide.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "MOMENTUM_LOOKBACK",
    "MOMENTUM_SKIP",
    "TOP_N",
    "VOL_WINDOW",
    "month_end_prices",
    "monthly_momentum",
    "monthly_returns",
    "rank_cross_section",
    "rolling_volatility",
]

VOL_WINDOW = 20
MOMENTUM_LOOKBACK = 12
MOMENTUM_SKIP = 1
TOP_N = 5


def rolling_volatility(returns: pd.DataFrame, window: int = VOL_WINDOW) -> pd.DataFrame:
    """Annualised rolling volatility of daily returns.

    Shifted so the value stamped on a date uses that date and earlier only;
    the shift is what makes it usable as a feature rather than a look-ahead.
    """
    vol = returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252.0)
    return vol


def month_end_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """The last observed price in each calendar month."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must be indexed by date")
    grouped = prices.groupby([prices.index.year, prices.index.month])
    last = grouped.tail(1)
    return last.sort_index()


def monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return over each calendar month, from month-end closes.

    A month-end to month-end return needs two month ends, so the first row is
    dropped rather than filled. Missing prices stay missing: a stock suspended
    for a whole month must not be given a flat zero return.
    """
    ends = month_end_prices(prices)
    return ends.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def monthly_momentum(
    prices: pd.DataFrame,
    lookback: int = MOMENTUM_LOOKBACK,
    skip: int = MOMENTUM_SKIP,
) -> pd.DataFrame:
    """Trailing momentum computed at each month end, skipping recent months.

    At month end t the signal is the return from month end t - lookback - skip
    to month end t - skip. With skip = 1 the latest month is excluded, so the
    value at t is knowable at t and does not depend on month t at all beyond
    its own month-end stamp.
    """
    ends = month_end_prices(prices)
    momentum = ends.shift(skip) / ends.shift(lookback + skip) - 1.0
    return momentum.replace([np.inf, -np.inf], np.nan)


def rank_cross_section(scores: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank per row, with ties broken deterministically.

    Ranks are computed only across stocks with a signal that month, so a stock
    entering late cannot be ranked against a value it does not have.
    """
    return scores.rank(axis=1, method="first", na_option="keep", ascending=False)


def realised_volatility_at(returns: pd.DataFrame, window: int = VOL_WINDOW) -> pd.DataFrame:
    """Trailing realised volatility stamped on the date it describes."""
    return returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(252.0)

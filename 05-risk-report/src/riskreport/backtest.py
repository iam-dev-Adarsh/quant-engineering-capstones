"""Month-end rebalanced portfolios held for the following month.

At each month end the covariance is estimated from the 252 trading days
strictly before that date, weights are fixed, and the portfolio earns the next
month daily returns. Nothing at or after the decision date enters the estimate,
so the reported months are out-of-sample by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import covariance, portfolios

__all__ = [
    "BACKTEST_START",
    "Backtest",
    "rebalance_dates",
    "run_backtests",
    "weight_history",
]

WINDOW = covariance.WINDOW
BACKTEST_START = "2006-01-01"


def rebalance_dates(prices: pd.DataFrame, minimum_history: int = WINDOW) -> pd.DatetimeIndex:
    """Month-end dates that have at least minimum_history returns behind them."""
    returns = prices.pct_change(fill_method=None).dropna()
    ends = prices.groupby([prices.index.year, prices.index.month]).tail(1).index
    # Count only returns strictly before each month end; the decision day itself
    # is not part of the history that feeds the estimate.
    return pd.DatetimeIndex([stamp for stamp in ends if len(returns.loc[:stamp]) > minimum_history])


def _window_before(returns: pd.DataFrame, stamp: pd.Timestamp, window: int) -> pd.DataFrame:
    """The last `window` returns ending strictly before `stamp`.

    The decision day is excluded explicitly: its return is known at the close,
    but it belongs to the month being decided, not to the history behind the
    decision.
    """
    history = returns.loc[:stamp]
    history = history[history.index < stamp]
    return history.dropna().tail(window)


def weight_history(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Weights for every portfolio at every rebalance date."""
    returns = prices.pct_change(fill_method=None)
    dates = rebalance_dates(prices)
    columns = prices.columns
    books: dict[str, list[np.ndarray]] = {name: [] for name in portfolios.PORTFOLIOS}
    stamps: list[pd.Timestamp] = []

    for stamp in dates:
        window = _window_before(returns, stamp, WINDOW)
        if len(window) < WINDOW:
            continue
        sample = covariance.sample_covariance(window)
        shrunk = covariance.ledoit_wolf_covariance(window)
        stamps.append(stamp)
        for name in portfolios.PORTFOLIOS:
            books[name].append(portfolios.weights_for(name, sample, shrunk))

    return {
        name: pd.DataFrame(rows, index=pd.DatetimeIndex(stamps), columns=columns)
        for name, rows in books.items()
    }


@dataclass(frozen=True, slots=True)
class Backtest:
    """Weights, the daily returns they produced, and the covariance behind them."""

    name: str
    weights: pd.DataFrame
    daily: pd.Series
    sample_cov: dict[pd.Timestamp, np.ndarray]

    @property
    def start(self) -> pd.Timestamp:
        return self.daily.index.min()

    @property
    def end(self) -> pd.Timestamp:
        return self.daily.index.max()


def run_backtests(prices: pd.DataFrame) -> dict[str, Backtest]:
    """Hold each portfolio from its rebalance date until the next one."""
    returns = prices.pct_change(fill_method=None)
    books = weight_history(prices)
    stamps = pd.DatetimeIndex(books["equal_weight"].index)

    covs: dict[pd.Timestamp, np.ndarray] = {}
    for stamp in stamps:
        window = _window_before(returns, stamp, WINDOW)
        covs[stamp] = covariance.sample_covariance(window)

    results: dict[str, Backtest] = {}
    index = prices.index
    for name in portfolios.PORTFOLIOS:
        weight_frame = books[name]
        daily = pd.Series(0.0, index=index, dtype="float64")
        for position, stamp in enumerate(stamps):
            stop = stamps[position + 1] if position + 1 < len(stamps) else index[-1]
            held = index[(index > stamp) & (index <= stop)]
            if len(held) == 0:
                continue
            block = returns.loc[held].fillna(0.0)
            daily.loc[held] = block.to_numpy() @ weight_frame.loc[stamp].to_numpy()
        traded = daily.loc[daily.index > stamps[0]]
        results[name] = Backtest(name=name, weights=weight_frame, daily=traded, sample_cov=covs)
    return results
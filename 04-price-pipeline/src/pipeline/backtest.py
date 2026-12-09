"""Long-short momentum backtest, vectorised.

The shift is the whole point. A signal stamped at month end t is formed from
data up to t, but it cannot be traded at t: the close is the moment the
information arrives. `positions` therefore calls `.shift(1)` on the weights, so
the book held during month t+1 is the one built at t. Removing that shift is
the deliberate mistake the truncation test has to catch, which is why the shift
lives inside this function rather than in the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .signals import TOP_N

__all__ = [
    "EXECUTION_LAG",
    "Backtest",
    "backtest",
    "positions",
]

EXECUTION_LAG = 1
# Each leg carries this share of capital, so a fully invested book has gross
# exposure 2 * LEG_WEIGHT and net exposure exactly zero.
LEG_WEIGHT = 0.5


@dataclass(frozen=True, slots=True)
class Backtest:
    """Weights, the return of each leg, and the resulting equity curve."""

    weights: pd.DataFrame
    gross: pd.DataFrame
    long_leg: pd.Series
    short_leg: pd.Series
    net: pd.Series
    equity: pd.Series
    lag: int = EXECUTION_LAG

    @property
    def monthly_returns(self) -> pd.Series:
        return self.net.dropna()

    def summary(self) -> dict[str, float]:
        net = self.monthly_returns
        if net.empty:
            return {}
        years = len(net) / 12.0
        growth = float(self.equity.dropna().iloc[-1])
        annual = growth ** (1.0 / years) - 1.0 if years > 0 and growth > 0 else np.nan
        vol = float(net.std(ddof=1) * np.sqrt(12.0))
        return {
            "months": float(len(net)),
            "annual_return": float(annual),
            "annual_vol": vol,
            "sharpe": float(annual / vol) if vol > 0 else np.nan,
            "growth": growth,
            "worst_month": float(net.min()),
            "hit_rate": float((net > 0).mean()),
        }


def positions(scores: pd.DataFrame, top_n: int = TOP_N, lag: int = EXECUTION_LAG) -> pd.DataFrame:
    """Equal-weight long top_n, short bottom_n, lagged, dollar neutral, gross 1.


    The scores are ranked cross-sectionally each month. Stocks with no signal
    that month are excluded from both legs rather than ranked last, so the
    portfolio never shorts a stock merely because its data were missing.
    """
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    ranked = scores.rank(axis=1, method="first", na_option="keep", ascending=False)
    available = scores.notna().sum(axis=1)

    eligible = (available >= 2 * top_n).to_numpy()
    eligible_block = np.repeat(eligible[:, None], scores.shape[1], axis=1)
    ranks = ranked.to_numpy()
    count = available.to_numpy()[:, None]

    long_mask = (ranks <= top_n) & eligible_block
    short_mask = (ranks > count - top_n) & eligible_block

    weights = np.zeros(scores.shape, dtype="float64")
    weights[long_mask] = LEG_WEIGHT / top_n
    weights[short_mask] = -LEG_WEIGHT / top_n
    weights[~eligible] = 0.0
    weights = pd.DataFrame(weights, index=scores.index, columns=scores.columns)
    # A month with no eligible cross-section must be flat, not all-NaN.
    weights = weights.fillna(0.0)

    if lag:
        weights = weights.shift(lag).fillna(0.0)
    return weights


def backtest(
    scores: pd.DataFrame,
    monthly: pd.DataFrame,
    top_n: int = TOP_N,
    lag: int = EXECUTION_LAG,
) -> Backtest:
    """Vectorised long-short portfolio from a monthly score panel.

    weights is aligned to the return panel so that the book held for month t
    is multiplied by month t return, with no transpose loop and no per-date
    Python iteration.
    """
    book = positions(scores, top_n=top_n, lag=lag)
    aligned = book.reindex(index=monthly.index, columns=monthly.columns).fillna(0.0)
    held = aligned.loc[monthly.index]

    long_mask = held > 0
    short_mask = held < 0
    gross = held * monthly
    long_leg = gross.where(long_mask, 0.0).sum(axis=1)
    short_leg = gross.where(short_mask, 0.0).sum(axis=1)
    net = long_leg + short_leg

    equity = (1.0 + net.fillna(0.0)).cumprod()
    return Backtest(
        weights=held,
        gross=gross,
        long_leg=long_leg,
        short_leg=short_leg,
        net=net,
        equity=equity,
        lag=lag,
    )
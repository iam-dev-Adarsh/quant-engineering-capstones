"""The two checks that decide whether the report can be trusted.

The first asks whether a weight could have been known when it was used: if the
covariance behind it is rebuilt from prices cut at an earlier date, the weight
must not change. The second asks whether risk parity actually spread risk,
measured on the covariance matrix it was solved on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import backtest, covariance, portfolios

__all__ = [
    "LookaheadReport",
    "RiskReport",
    "lookahead_check",
    "risk_parity_report",
]


@dataclass(frozen=True, slots=True)
class LookaheadReport:
    """Result of rebuilding weights from truncated data."""

    compared: int
    mismatches: int
    first_divergence: pd.Timestamp | None

    @property
    def is_sound(self) -> bool:
        return self.mismatches == 0


@dataclass(frozen=True, slots=True)
class RiskReport:
    """How far each asset sits from an equal share of risk parity risk."""

    target: float
    worst_deviation: float
    worst_date: pd.Timestamp | None
    months: int

    @property
    def is_sound(self, tolerance: float = 0.01) -> bool:
        return self.worst_deviation <= tolerance


def _weights_before(prices: pd.DataFrame, stamp: pd.Timestamp) -> pd.DataFrame:
    """Weights formed from data strictly before `stamp`, stamped at `stamp`.

    Prices are cut at the day before `stamp` and the covariance is estimated
    from those rows only. The result is labelled with `stamp` so it can be
    compared directly against the full-data weights for that date.
    """
    cut = prices.loc[prices.index < stamp]
    returns = cut.pct_change(fill_method=None).dropna()
    if len(returns) < covariance.WINDOW:
        raise ValueError(f"only {len(returns)} returns before {stamp.date()}")
    window = returns.tail(covariance.WINDOW)
    sample = covariance.sample_covariance(window)
    shrunk = covariance.ledoit_wolf_covariance(window)
    # Portfolio names as the index, tickers as columns, matching the frames
    # that weight_history builds, so a single month can be compared directly.
    rows = {name: portfolios.weights_for(name, sample, shrunk) for name in portfolios.PORTFOLIOS}
    return pd.DataFrame.from_dict(rows, orient="index", columns=prices.columns)


def lookahead_check(prices: pd.DataFrame, sample: int = 12) -> LookaheadReport:
    """Rebuild weights from data cut before several dates and compare.

    Each cut keeps every price strictly before a chosen rebalance date and asks
    for the weights that date would then produce. A weight that changes when
    later prices are removed was using them.
    """
    full = backtest.weight_history(prices)
    dates = full["equal_weight"].index
    if len(dates) == 0:
        raise ValueError("no rebalance dates available")
    step = max(1, len(dates) // sample)
    chosen = dates[::step][:sample]

    compared = 0
    mismatches = 0
    skipped = 0
    first: pd.Timestamp | None = None
    for stamp in chosen:
        try:
            truncated = _weights_before(prices, stamp)
        except ValueError:
            skipped += 1
            continue
        for name in portfolios.PORTFOLIOS:
            expected = full[name].loc[stamp].to_numpy()
            actual = truncated.loc[name].to_numpy()
            compared += 1
            if not np.allclose(expected, actual, atol=1e-10):
                mismatches += 1
                if first is None:
                    first = stamp
    # A check that compared nothing has found nothing, and must say so rather
    # than report a clean sheet.
    if compared == 0:
        raise ValueError(f"look-ahead check compared no weights ({skipped} cuts skipped)")
    return LookaheadReport(compared=compared, mismatches=mismatches, first_divergence=first)


def risk_parity_report(
    prices: pd.DataFrame, weights: pd.DataFrame, method: str = "sample"
) -> RiskReport:
    """Risk share of each ETF in risk parity, measured on the covariance used."""
    returns = prices.pct_change(fill_method=None)
    target = 1.0 / prices.shape[1]
    worst = 0.0
    worst_date: pd.Timestamp | None = None

    for stamp, row in weights.iterrows():
        window = backtest._window_before(returns, stamp, covariance.WINDOW)
        if len(window) < covariance.WINDOW:
            continue
        if method == "sample":
            cov = covariance.sample_covariance(window)
        else:
            cov = covariance.ledoit_wolf_covariance(window)
        contributions = portfolios.risk_contributions(row.to_numpy(), cov)
        shares = contributions / contributions.sum()
        deviation = float(np.abs(shares - target).max())
        if deviation > worst:
            worst = deviation
            worst_date = stamp
    return RiskReport(
        target=target,
        worst_deviation=worst,
        worst_date=worst_date,
        months=len(weights),
    )
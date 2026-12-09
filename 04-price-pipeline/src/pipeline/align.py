"""Execution-timing checks for the monthly book.

The truncation test covers signals that read the future. It cannot cover a
signal that is correct but traded instantly, because deleting the execution
shift changes no value dated at or before the cut. That fault needs its own
check, and it is the one that inflates a backtest most reliably.

The property that separates honest from optimistic is simple: the book held
over the return of month t must have been decided before month t began, so it
may depend only on month ends strictly earlier than t.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import backtest

__all__ = [
    "TimingReport",
    "execution_timing_report",
    "first_divergence",
]


@dataclass(frozen=True, slots=True)
class TimingReport:
    """How far back each month book was decided."""

    lag_months: pd.Series
    violations: int

    @property
    def is_sound(self) -> bool:
        return self.violations == 0

    def describe(self) -> str:
        if self.is_sound:
            return "sound: every book is decided from month ends strictly before it trades"
        return f"violation: {self.violations} months trade a book decided in the same month"


def execution_timing_report(
    scores: pd.DataFrame,
    weights: pd.DataFrame,
) -> TimingReport:
    """Measure, month by month, how stale each book is.

    For each month t the book is rebuilt from the score panel truncated at
    t-1. If it matches the book actually held, the decision used no data from
    month t and the lag is at least one month. A book rebuilt from scores at t
    itself matches only when the execution shift has been removed.
    """
    scores = scores.sort_index()
    weights = weights.reindex(index=scores.index, columns=scores.columns)
    index = scores.index

    lags = pd.Series(index=index, dtype="float64")
    violations = 0
    for position, _stamp in enumerate(index):
        if position < 2:
            lags.iloc[position] = float("nan")
            continue
        held = weights.iloc[position].fillna(0.0)
        if held.abs().sum() == 0:
            lags.iloc[position] = float("nan")
            continue
        decided = 0.0
        for back in range(1, min(position, 24) + 1):
            prior = scores.iloc[: position - back + 1]
            rebuilt = backtest.positions(prior, lag=0).iloc[-1]
            if rebuilt.round(12).equals(held.round(12)):
                decided = float(back)
                break
        lags.iloc[position] = decided
        if decided == 0.0:
            # Not reproduced by any earlier cut, so it used the current month.
            current = backtest.positions(scores.iloc[: position + 1], lag=0).iloc[-1]
            if current.round(12).equals(held.round(12)):
                violations += 1
    return TimingReport(lag_months=lags, violations=violations)


def first_divergence(
    scores: pd.DataFrame,
    left_lag: int = backtest.EXECUTION_LAG,
    right_lag: int = 0,
) -> pd.Timestamp | None:
    """First month where two execution lags give a different book."""
    left = backtest.positions(scores, lag=left_lag)
    right = backtest.positions(scores, lag=right_lag)
    changed = (left.fillna(0.0) - right.fillna(0.0)).abs().sum(axis=1) > 0
    return next((stamp for stamp, flag in changed.items() if flag), None)
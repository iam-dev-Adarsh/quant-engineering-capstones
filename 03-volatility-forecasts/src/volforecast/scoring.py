"""Loss functions and walk-forward scoring.

QLIKE is the primary criterion because volatility is estimated, not observed:
it is a consistent loss for the variance forecast even when the target is a
noisy proxy, which squared error is not. Both are reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "ForecastScore",
    "WalkForward",
    "mse",
    "qlike",
    "run_walk_forward",
    "skill_score",
    "zero_return_days",
]


def qlike(forecast: np.ndarray, target: np.ndarray) -> float:
    """QLIKE loss, averaged over the usable observations.

    qlike(v, r2) = r2/v - log(r2/v) - 1

    The expression is written in terms of the ratio so a scale error cannot hide.
    It is non-negative and zero only when the forecast equals the target exactly.

    A day with an exactly zero return has infinite loss under QLIKE, since the
    log term diverges. Those days are excluded rather than clipped to an arbitrary
    floor, and the count is reported through `zero_return_days` so the exclusion
    is visible instead of quietly changing the sample.
    """
    variance = np.asarray(forecast, dtype="float64")
    realised = np.asarray(target, dtype="float64")
    if variance.shape != realised.shape:
        raise ValueError("forecast and target must have the same shape")
    if np.any(variance <= 0.0):
        raise ValueError("QLIKE needs strictly positive variance forecasts")
    usable = realised > 0.0
    if not usable.any():
        raise ValueError("no observations have a positive squared return")
    ratio = realised[usable] / variance[usable]
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def zero_return_days(target: np.ndarray) -> int:
    """Number of days with an exactly zero return, which QLIKE cannot score."""
    return int(np.sum(np.asarray(target, dtype="float64") <= 0.0))


def mse(forecast: np.ndarray, target: np.ndarray) -> float:
    """Mean squared error between the variance forecast and the proxy."""
    variance = np.asarray(forecast, dtype="float64")
    realised = np.asarray(target, dtype="float64")
    if variance.shape != realised.shape:
        raise ValueError("forecast and target must have the same shape")
    return float(np.mean((realised - variance) ** 2))


def skill_score(loss: float, baseline_loss: float) -> float:
    """Fractional reduction in loss against the baseline.

    Positive means the forecast beat the baseline. Zero means it matched it, and
    negative means it lost. This is the standard convention.
    """
    if baseline_loss <= 0.0:
        raise ValueError("baseline loss must be positive")
    return 1.0 - loss / baseline_loss


@dataclass(frozen=True, slots=True)
class ForecastScore:
    """One forecaster scored over the test window."""

    name: str
    observations: int
    qlike: float
    mse: float
    qlike_skill: float
    mse_skill: float
    qlike_observations: int = 0
    zero_returns: int = 0


@dataclass(frozen=True, slots=True)
class WalkForward:
    """Every forecast aligned on the shared test window, plus the scores."""

    forecasts: pd.DataFrame
    realised: pd.Series
    scores: list[ForecastScore]

    @property
    def best_by_qlike(self) -> ForecastScore:
        return min(self.scores, key=lambda score: score.qlike)


def run_walk_forward(
    forecasts: dict[str, pd.Series],
    realised: pd.Series,
    baseline: str,
) -> WalkForward:
    """Score every forecaster against the same days.

    The comparison is only fair on days where every forecaster exists, so the
    index is the intersection rather than each series judged on its own tail.
    That difference matters: a forecaster that starts later would otherwise be
    scored on a different, possibly easier, stretch of history.
    """
    if baseline not in forecasts:
        raise ValueError(f"baseline {baseline!r} is not among the forecasts")

    frame = pd.concat(forecasts, axis=1)
    frame.columns = list(forecasts)
    target = realised.reindex(frame.index)

    valid = target.notna() & frame.notna().all(axis=1)
    frame = frame[valid]
    target = target[valid]
    if frame.empty:
        raise ValueError("no overlapping days to score")

    values = target.to_numpy()
    zeros = zero_return_days(values)
    baseline_qlike = qlike(frame[baseline].to_numpy(), values)
    baseline_mse = mse(frame[baseline].to_numpy(), values)

    scores = []
    for name in frame.columns:
        column = frame[name].to_numpy()
        loss = qlike(column, values)
        error = mse(column, values)
        scores.append(
            ForecastScore(
                name=str(name),
                observations=int(frame.shape[0]),
                qlike=loss,
                mse=error,
                qlike_skill=skill_score(loss, baseline_qlike),
                mse_skill=skill_score(error, baseline_mse),
                qlike_observations=int(values.size - zeros),
                zero_returns=zeros,
            )
        )

    return WalkForward(forecasts=frame, realised=target, scores=scores)

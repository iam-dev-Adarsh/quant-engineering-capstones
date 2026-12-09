"""Three one-day-ahead variance forecasts, each using only earlier days.

Every function here returns a series aligned so that the value at position i is
the forecast made using returns 0..i-1, to be compared against return i. That
alignment is the whole contract, and `test_no_lookahead.py` enforces it by
perturbing a single day and asserting nothing at or before it moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "EWMA_LAMBDA",
    "GARCH",
    "ROLLING_WINDOW",
    "ewma_variance",
    "fit_garch",
    "garch_variance",
    "rolling_variance",
]

ROLLING_WINDOW = 20
EWMA_LAMBDA = 0.94

# Below this gap the variance process is treated as integrated. The optimiser
# can land on persistence = 1.0 exactly, and dividing by that gap is a crash.
INTEGRATED_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class GARCH:
    """Fitted GARCH(1,1) parameters from one refit."""

    omega: float
    alpha: float
    beta: float

    @property
    def persistence(self) -> float:
        """alpha + beta. At or above 1 the process has no finite variance."""
        return self.alpha + self.beta

    @property
    def long_run_variance(self) -> float:
        """The unconditional variance omega / (1 - alpha - beta).

        When persistence reaches 1 the process is integrated and this is infinite.
        The optimiser hits exactly 1.0 on some windows, so the caller must be able
        to detect that rather than divide by zero; `is_integrated` reports it and
        the recursion falls back to the sample variance.
        """
        gap = 1.0 - self.persistence
        if gap <= INTEGRATED_TOLERANCE:
            return float("inf")
        return self.omega / gap

    @property
    def is_integrated(self) -> bool:
        """True when alpha + beta has reached the unit-root boundary."""
        return (1.0 - self.persistence) <= INTEGRATED_TOLERANCE


def rolling_variance(returns: pd.Series, window: int = ROLLING_WINDOW) -> pd.Series:
    """Baseline: the sample variance of the previous `window` returns.

    Uses ddof=1. The first `window` entries have no complete window behind them
    and are dropped rather than filled, so a caller that forgets to drop them
    cannot silently score a forecast built on nothing.
    """
    if window < 2:
        raise ValueError(f"window must be at least 2, got {window}")
    values = returns.astype("float64")
    forecast = values.rolling(window=window, min_periods=window).var(ddof=1)
    # Shift by one so position i holds the forecast built from i-window..i-1.
    shifted = forecast.shift(1)
    shifted.name = f"rolling_{window}"
    return shifted.dropna()


def ewma_variance(
    returns: pd.Series, lam: float = EWMA_LAMBDA, initial: float | None = None
) -> pd.Series:
    """RiskMetrics EWMA recursion: v[t] = lam * v[t-1] + (1 - lam) * r[t-1]^2.

    The recursion is seeded with the variance of the first `seed_window` returns,
    which is estimated once and never touched again. A common shortcut is to seed
    with r[0]^2, which injects a single day into the level of the whole series.
    """
    if not 0.0 < lam < 1.0:
        raise ValueError(f"lambda must lie in (0, 1), got {lam}")
    values = np.asarray(returns, dtype="float64")
    seed_window = ROLLING_WINDOW
    if values.size < seed_window + 1:
        raise ValueError(f"need at least {seed_window + 1} returns")

    # The first forecast is for day `seed_window`, built from days 0..seed_window-1.
    # After emitting it, the recursion absorbs that day's return before the next
    # forecast, so v[t+1] depends on r[t] and never on r[t+1].
    variance = np.empty(values.size - seed_window, dtype="float64")
    previous = float(np.var(values[:seed_window], ddof=1)) if initial is None else initial

    for offset in range(variance.size):
        index = seed_window + offset
        variance[offset] = previous
        previous = lam * previous + (1.0 - lam) * values[index] ** 2

    result = pd.Series(variance, index=returns.index[seed_window:], name=f"ewma_{lam}")
    return result


def fit_garch(returns: np.ndarray, mean: str = "Zero") -> GARCH:
    """Fit GARCH(1,1) by maximum likelihood on standardised returns.

    The mean is fixed at zero rather than estimated: daily equity returns have a
    tiny mean relative to their standard deviation, and estimating it adds a
    parameter that dominates nothing. The scale is handled by `rescale=True` in
    the caller, since raw returns of order 1e-4 make the optimiser struggle.
    """
    from arch import arch_model

    values = np.asarray(returns, dtype="float64")
    if values.size < 100:
        raise ValueError(f"need at least 100 returns to fit GARCH, got {values.size}")

    # arch works better on percent-scale data; fit there and convert back.
    scaled = values * 100.0
    model = arch_model(scaled, mean=mean, vol="GARCH", p=1, q=1, rescale=False)
    result = model.fit(disp="off", show_warning=False)

    omega = float(result.params["omega"])
    alpha = float(result.params["alpha[1]"])
    beta = float(result.params["beta[1]"])
    # Variance of a percent-scale series is 1e4 times the decimal-scale variance.
    return GARCH(omega=omega / 10_000.0, alpha=alpha, beta=beta)


def garch_variance(
    returns: pd.Series,
    refit_dates: pd.DatetimeIndex,
) -> pd.Series:
    """One-day-ahead GARCH variance, parameters refitted at each date.

    Between refits the recursion runs forward using the fitted parameters and the
    realised squared returns, so the forecast still updates daily while the
    parameters stay fixed. A refit at date d uses returns strictly before d.
    """
    values = np.asarray(returns, dtype="float64")
    dates = returns.index
    if len(refit_dates) == 0:
        raise ValueError("no refit dates supplied")

    forecasts = np.full(values.size, np.nan, dtype="float64")
    parameters: GARCH | None = None
    previous_variance = float("nan")

    refit_set = set(refit_dates)
    minimum_train = 100

    for index in range(values.size):
        date = dates[index]
        # Refit before forecasting so the fit sees only data up to index-1.
        if date in refit_set and index >= minimum_train:
            history = values[max(0, index - 3_000) : index]
            parameters = fit_garch(history)
            # Seed the recursion with the unconditional variance implied by the fit.
            # An integrated fit has no unconditional variance, so fall back to the
            # sample variance of the same history instead of dividing by zero.
            previous_variance = parameters.long_run_variance
            if not np.isfinite(previous_variance) or previous_variance <= 0.0:
                previous_variance = float(np.var(history, ddof=1))

        if parameters is None:
            continue

        forecasts[index] = previous_variance
        previous_variance = (
            parameters.omega
            + parameters.alpha * values[index] ** 2
            + parameters.beta * previous_variance
        )

    result = pd.Series(forecasts, index=dates, name="garch")
    return result.dropna()


def monthly_refit_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of each month, which is when parameters are refreshed."""
    frame = index.to_series(index=index)
    groups = frame.groupby([index.year, index.month])
    return pd.DatetimeIndex([group.iloc[0] for _, group in groups])

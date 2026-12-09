"""Kelly sizing experiment on a biased even-money coin.

One thousand bettors each place one thousand even-money bets on a coin that
pays 1:1 and wins with probability 0.55. Three staking rules are compared:
half Kelly, full Kelly, and double Kelly.

All three rules see the same coin flips. That is a paired design: the
difference between the curves is caused by position sizing, not by luck.
Wealth is tracked as a multiple of the starting bankroll.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .simulate import DEFAULT_SEED

__all__ = [
    "BETS",
    "BETTORS",
    "KELLY_MULTIPLES",
    "WIN_PROBABILITY",
    "KellyRun",
    "kelly_fraction",
    "simulate_kelly",
]

BETTORS = 1_000
BETS = 1_000
WIN_PROBABILITY = 0.55

# Label, multiple of the Kelly fraction.
KELLY_MULTIPLES: tuple[tuple[str, float], ...] = (
    ("half", 0.5),
    ("full", 1.0),
    ("double", 2.0),
)


@dataclass(frozen=True, slots=True)
class KellyRun:
    """Result of the sizing experiment.

    `medians` holds the median wealth multiple after each bet, indexed
    from 0 (starting bankroll) to `bets`. `growth_rates` holds the
    theoretical expected log growth per bet for each staking rule.
    """

    win_probability: float
    bettors: int
    bets: int
    kelly_fraction: float
    bet_fractions: dict[str, float]
    medians: dict[str, NDArray[np.float64]]
    final_medians: dict[str, float]
    growth_rates: dict[str, float]


def kelly_fraction(win_probability: float) -> float:
    """Optimal fraction of bankroll for an even-money bet.

    Maximize p log(1 + f) + (1 - p) log(1 - f). The first-order condition
    gives f* = 2p - 1 for a 1:1 payoff.
    """
    if not 0.5 < win_probability < 1.0:
        raise ValueError(f"win_probability must be in (0.5, 1.0), got {win_probability}")
    return 2.0 * win_probability - 1.0


def _growth_rate(win_probability: float, fraction: float) -> float:
    return (
        win_probability * math.log1p(fraction)
        + (1.0 - win_probability) * math.log1p(-fraction)
    )


def simulate_kelly(
    *,
    bettors: int = BETTORS,
    bets: int = BETS,
    win_probability: float = WIN_PROBABILITY,
    seed: int = DEFAULT_SEED,
) -> KellyRun:
    """Simulate the three staking rules on one shared sequence of flips.

    Returns median wealth after every bet. The median is the relevant
    statistic here: the mean at double Kelly is dragged upward by a small
    number of surviving paths and hides the typical outcome.
    """
    if bettors < 1 or bets < 1:
        raise ValueError("bettors and bets must be positive")

    optimal = kelly_fraction(win_probability)
    rng = np.random.default_rng(seed)
    wins = rng.random((bets, bettors)) < win_probability

    start = np.ones((1, bettors), dtype=np.float64)
    medians: dict[str, NDArray[np.float64]] = {}
    final_medians: dict[str, float] = {}
    bet_fractions: dict[str, float] = {}
    growth_rates: dict[str, float] = {}

    for label, multiple in KELLY_MULTIPLES:
        fraction = optimal * multiple
        if fraction >= 1.0:
            raise ValueError(
                f"{label} Kelly fraction {fraction:.4f} must be below 1; "
                "reduce the multiple or the win probability"
            )

        per_bet = np.where(wins, 1.0 + fraction, 1.0 - fraction)
        paths = np.cumprod(per_bet, axis=0)
        wealth = np.vstack((start, paths))
        curve = np.median(wealth, axis=1)

        medians[label] = curve
        final_medians[label] = float(curve[-1])
        bet_fractions[label] = fraction
        growth_rates[label] = _growth_rate(win_probability, fraction)

    return KellyRun(
        win_probability=win_probability,
        bettors=bettors,
        bets=bets,
        kelly_fraction=optimal,
        bet_fractions=bet_fractions,
        medians=medians,
        final_medians=final_medians,
        growth_rates=growth_rates,
    )

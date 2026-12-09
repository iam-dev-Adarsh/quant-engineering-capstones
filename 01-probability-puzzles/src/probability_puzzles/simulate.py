"""Vectorized Monte Carlo estimators for the ten puzzles.

Each simulator draws one million trials by default and returns an
:class:`Estimate` carrying the point estimate and its standard error. The
time dimension is vectorized on purpose: no simulator loops over trials, and
path-dependent games loop over rounds with every live trial updated at once.

Reproducibility: every simulator derives an independent stream from a master
seed through :class:`numpy.random.SeedSequence`. The same seed and trials
therefore reproduce the same numbers on any machine and any NumPy version
that follows the Generator contract.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from . import exact

__all__ = [
    "ACCEPTANCE_SIGMAS",
    "Estimate",
    "simulate_broken_stick",
    "simulate_coupon_collector",
    "simulate_craps_pass_line",
    "simulate_flush",
    "simulate_gamblers_ruin",
    "simulate_matching_hats",
    "simulate_monty_hall",
    "simulate_points_in_semicircle",
    "simulate_positive_test",
    "simulate_shared_birthday",
]

DEFAULT_TRIALS = 1_000_000
DEFAULT_SEED = 1729
ACCEPTANCE_SIGMAS = 3.0

_DEAL_CHUNK = 250_000
_MAX_WALK_ROUNDS = 10_000
_MAX_CRAPS_ROLLS = 10_000

_STREAMS = (
    "flush",
    "positive_test",
    "monty_hall",
    "matching_hats",
    "shared_birthday",
    "gamblers_ruin",
    "broken_stick",
    "semicircle",
    "coupon_collector",
    "craps",
)


@dataclass(frozen=True, slots=True)
class Estimate:
    """A Monte Carlo estimate and the standard error of its estimator.

    `trials` is the number of simulated units (people, hands, games). For
    conditional estimates the standard error may use a smaller effective
    sample; that choice is documented on the simulator.
    """

    trials: int
    value: float
    standard_error: float


def _rng(seed: int, stream: str) -> np.random.Generator:
    """Return the Generator for one puzzle, independent of the others."""
    children = np.random.SeedSequence(seed).spawn(len(_STREAMS))
    return np.random.default_rng(children[_STREAMS.index(stream)])


def _bernoulli(success: NDArray[np.bool_], trials: int) -> Estimate:
    """Estimate a probability and the binomial standard error."""
    value = float(np.count_nonzero(success)) / trials
    standard_error = math.sqrt(value * (1.0 - value) / trials)
    return Estimate(trials=trials, value=value, standard_error=standard_error)


def _mean(samples: NDArray[np.integer] | NDArray[np.floating], trials: int) -> Estimate:
    """Estimate a mean and the standard error of the sample mean."""
    value = float(np.mean(samples))
    standard_error = float(np.std(samples, ddof=1) / math.sqrt(trials))
    return Estimate(trials=trials, value=value, standard_error=standard_error)


def _deal_five_suits(trials: int, rng: np.random.Generator) -> NDArray[np.uint8]:
    """Deal five distinct cards per trial and return their suits.

    A full 52-card deck per trial would cost 52 bytes times one million
    trials. Instead, the deck is materialized in chunks and a partial
    Fisher-Yates shuffle selects the first five cards without replacement.
    Every ordered five-card sample is equally likely.
    """
    suits = np.empty((trials, exact.CARDS_PER_HAND), dtype=np.uint8)
    deck = np.arange(exact.DECK_SIZE, dtype=np.uint8)

    for start in range(0, trials, _DEAL_CHUNK):
        stop = min(start + _DEAL_CHUNK, trials)
        block = stop - start
        cards = np.tile(deck, (block, 1))
        rows = np.arange(block)

        for position in range(exact.CARDS_PER_HAND):
            swap = rng.integers(position, exact.DECK_SIZE, size=block)
            held = cards[:, position].copy()
            cards[:, position] = cards[rows, swap]
            cards[rows, swap] = held

        suits[start:stop] = cards[:, : exact.CARDS_PER_HAND] // exact.RANKS_PER_SUIT

    return suits


def simulate_flush(
    *, trials: int = DEFAULT_TRIALS, seed: int = DEFAULT_SEED
) -> Estimate:
    """Simulate whether five cards share a suit."""
    rng = _rng(seed, "flush")
    suits = _deal_five_suits(trials, rng)
    flush = np.all(suits == suits[:, :1], axis=1)
    return _bernoulli(flush, trials)


def simulate_positive_test(
    prevalence: Fraction = exact.DISEASE_PREVALENCE,
    sensitivity: Fraction = exact.TEST_SENSITIVITY,
    specificity: Fraction = exact.TEST_SPECIFICITY,
    *,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Simulate a population, test everyone, and condition on positives.

    The standard error uses the number of positive tests, not the total
    population: the posterior is a proportion among positives, so that is
    the effective sample size.
    """
    rng = _rng(seed, "positive_test")
    diseased = rng.random(trials) < float(prevalence)
    positive_rate = np.where(
        diseased,
        float(sensitivity),
        float(1 - specificity),
    )
    positive = rng.random(trials) < positive_rate

    n_positive = int(np.count_nonzero(positive))
    if n_positive == 0:
        raise RuntimeError("no positive tests in the simulated population")

    value = float(np.count_nonzero(diseased & positive)) / n_positive
    standard_error = math.sqrt(value * (1.0 - value) / n_positive)
    return Estimate(trials=trials, value=value, standard_error=standard_error)


def simulate_monty_hall(
    *, trials: int = DEFAULT_TRIALS, seed: int = DEFAULT_SEED
) -> Estimate:
    """Simulate the switch strategy and return its win rate.

    The host chooses uniformly among the one or two doors that are neither
    the prize nor the first pick. The remaining door is the switch.
    """
    rng = _rng(seed, "monty_hall")
    prize = rng.integers(0, 3, size=trials)
    first_pick = rng.integers(0, 3, size=trials)
    doors = np.arange(3)

    allowed = (doors[None, :] != prize[:, None]) & (doors[None, :] != first_pick[:, None])
    keys = np.where(allowed, rng.random((trials, 3)), np.inf)
    host = keys.argmin(axis=1)

    switched = 3 - first_pick - host
    return _bernoulli(switched == prize, trials)


def simulate_matching_hats(
    n_hats: int = exact.HATS,
    *,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Simulate random returns and count trials with no correct hat."""
    if n_hats < 1:
        raise ValueError(f"n_hats must be positive, got {n_hats}")

    rng = _rng(seed, "matching_hats")
    keys = rng.random((trials, n_hats))
    returned = np.argsort(keys, axis=1)
    no_match = ~np.any(returned == np.arange(n_hats), axis=1)
    return _bernoulli(no_match, trials)


def simulate_shared_birthday(
    n_people: int = exact.BIRTHDAY_PEOPLE,
    days: int = exact.DAYS_PER_YEAR,
    *,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Simulate birthdays and count trials with at least one shared day."""
    if n_people < 1 or days < 1:
        raise ValueError("n_people and days must be positive")

    rng = _rng(seed, "shared_birthday")
    birthdays = rng.integers(0, days, size=(trials, n_people), dtype=np.int32)
    birthdays.sort(axis=1)
    shared = np.any(np.diff(birthdays, axis=1) == 0, axis=1)
    return _bernoulli(shared, trials)


def simulate_gamblers_ruin(
    win_probability: Fraction = exact.RUIN_WIN_PROBABILITY,
    start: int = exact.RUIN_START,
    target: int = exact.RUIN_TARGET,
    *,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Simulate unit bets until every walk hits 0 or the target.

    Rounds are vectorized and only live walks are advanced. This avoids
    storing a trials-by-rounds path matrix, which would dominate memory.
    """
    if not 0 < win_probability < 1:
        raise ValueError(f"win_probability must be in (0, 1), got {win_probability}")
    if start < 1 or target <= start:
        raise ValueError(f"need 1 <= start < target, got start={start}, target={target}")

    rng = _rng(seed, "gamblers_ruin")
    position = np.full(trials, start, dtype=np.int32)
    active = np.ones(trials, dtype=bool)
    p = float(win_probability)

    for _ in range(_MAX_WALK_ROUNDS):
        live = np.flatnonzero(active)
        if live.size == 0:
            break
        win = rng.random(live.size) < p
        position[live] += np.where(win, 1, -1).astype(np.int32)
        active[live] = (position[live] > 0) & (position[live] < target)
    else:
        raise RuntimeError("gambler's ruin did not absorb within the round budget")

    return _bernoulli(position >= target, trials)


def simulate_broken_stick(
    *, trials: int = DEFAULT_TRIALS, seed: int = DEFAULT_SEED
) -> Estimate:
    """Simulate two uniform cuts and test the triangle inequalities."""
    rng = _rng(seed, "broken_stick")
    cuts = rng.random((trials, 2))
    cuts.sort(axis=1)

    first = cuts[:, 0]
    second = cuts[:, 1] - cuts[:, 0]
    third = 1.0 - cuts[:, 1]
    triangle = (first + second > third) & (first + third > second) & (second + third > first)
    return _bernoulli(triangle, trials)


def simulate_points_in_semicircle(
    points: int = exact.SEMICIRCLE_POINTS,
    *,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Simulate uniform points and test whether one gap is at least half the circle.

    Points lie in some semicircle exactly when the largest circular gap
    between consecutive points is at least 1/2.
    """
    if points < 2:
        raise ValueError(f"points must be at least 2, got {points}")

    rng = _rng(seed, "semicircle")
    angles = rng.random((trials, points))
    angles.sort(axis=1)

    gaps = np.diff(angles, axis=1)
    wrap = 1.0 - (angles[:, -1] - angles[:, 0])
    largest = np.maximum(np.max(gaps, axis=1), wrap)
    return _bernoulli(largest >= 0.5, trials)


def simulate_coupon_collector(
    coupons: int = exact.COUPONS,
    *,
    trials: int = DEFAULT_TRIALS,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Simulate collection time as a sum of geometric waiting times.

    When `remaining` coupons are still unseen, the next draw is new with
    probability `remaining / n`, so that wait is geometric. Summing the n
    waits gives the number of boxes opened.
    """
    if coupons < 1:
        raise ValueError(f"coupons must be positive, got {coupons}")

    rng = _rng(seed, "coupon_collector")
    draws = np.zeros(trials, dtype=np.int32)
    for remaining in range(coupons, 0, -1):
        draws += rng.geometric(remaining / coupons, size=trials).astype(np.int32)
    return _mean(draws, trials)


def simulate_craps_pass_line(
    *, trials: int = DEFAULT_TRIALS, seed: int = DEFAULT_SEED
) -> Estimate:
    """Simulate pass-line bets through the come-out and point phases.

    Each round resolves every live game: come-out totals settle at once,
    other totals set the point, and point-phase totals win on the point or
    lose on seven.
    """
    rng = _rng(seed, "craps")
    point = np.zeros(trials, dtype=np.int8)
    active = np.ones(trials, dtype=bool)
    won = np.zeros(trials, dtype=bool)

    for _ in range(_MAX_CRAPS_ROLLS):
        live = np.flatnonzero(active)
        if live.size == 0:
            break

        total = rng.integers(1, 7, size=live.size) + rng.integers(1, 7, size=live.size)
        current = point[live]
        come_out = current == 0

        win = come_out & ((total == 7) | (total == 11))
        lose = come_out & ((total == 2) | (total == 3) | (total == 12))
        on_point = ~come_out
        win |= on_point & (total == current)
        lose |= on_point & (total == 7)

        resolved = win | lose
        won[live[win]] = True
        active[live[resolved]] = False

        establish = come_out & ~resolved
        point[live[establish]] = total[establish].astype(np.int8)
    else:
        raise RuntimeError("craps games did not resolve within the roll budget")

    return _bernoulli(won, trials)

"""Closed-form solutions to ten classical probability puzzles.

Every answer is exact. All arithmetic here uses :class:`fractions.Fraction`;
floating point appears only when a result is compared with a simulation or
printed. That boundary is deliberate: an approximate answer cannot be used to
certify a simulation.

Each docstring states the event being measured and the convention behind it.
Where a puzzle is commonly stated in more than one way, the convention is
part of the answer, not a footnote.
"""

from __future__ import annotations

import math
from fractions import Fraction

__all__ = [
    "broken_stick",
    "coupon_collector",
    "craps_pass_line",
    "gamblers_ruin",
    "matching_hats",
    "monty_hall",
    "points_in_semicircle",
    "poker_flush",
    "positive_test",
    "shared_birthday",
]

DECK_SIZE = 52
CARDS_PER_HAND = 5
SUITS = 4
RANKS_PER_SUIT = 13

DISEASE_PREVALENCE = Fraction(1, 100)
TEST_SENSITIVITY = Fraction(99, 100)
TEST_SPECIFICITY = Fraction(99, 100)

HATS = 5
BIRTHDAY_PEOPLE = 23
DAYS_PER_YEAR = 365

RUIN_WIN_PROBABILITY = Fraction(49, 100)
RUIN_START = 10
RUIN_TARGET = 20

COUPONS = 6
SEMICIRCLE_POINTS = 3


def _check_probability(value: Fraction, name: str) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}")


def poker_flush() -> Fraction:
    """Probability that five cards dealt from a 52-card deck are suited.

    The event is "all five cards share one suit". It includes straight and
    royal flushes; it is the union of the poker ranks flush and straight
    flush, not the rank flush on its own.

    Counting: pick one of four suits, then five of its thirteen ranks.
    Divide by the number of unordered five-card hands.
    """
    suited_hands = SUITS * math.comb(RANKS_PER_SUIT, CARDS_PER_HAND)
    return Fraction(suited_hands, math.comb(DECK_SIZE, CARDS_PER_HAND))


def positive_test(
    prevalence: Fraction = DISEASE_PREVALENCE,
    sensitivity: Fraction = TEST_SENSITIVITY,
    specificity: Fraction = TEST_SPECIFICITY,
) -> Fraction:
    """Posterior probability of disease given one positive test.

    Bayes' theorem:

        P(D | +) = P(+ | D) P(D) / [P(+ | D) P(D) + P(+ | not D) P(not D)]

    Sensitivity is P(+ | D). Specificity is P(- | not D), so the false
    positive rate is 1 - specificity.
    """
    _check_probability(prevalence, "prevalence")
    _check_probability(sensitivity, "sensitivity")
    _check_probability(specificity, "specificity")

    true_positive = prevalence * sensitivity
    false_positive = (1 - prevalence) * (1 - specificity)
    return true_positive / (true_positive + false_positive)


def monty_hall(*, switch: bool = True) -> Fraction:
    """Probability of winning the prize under the standard Monty Hall rules.

    The host knows where the prize is, always opens a door with a goat,
    never opens the contestant's door, and always offers the switch.

    Sticking wins exactly when the first pick was correct: 1/3. Switching
    wins exactly when it was wrong: 2/3.
    """
    return Fraction(2, 3) if switch else Fraction(1, 3)


def _derangements(n: int) -> int:
    """Number of permutations of n items with no fixed point.

    Inclusion-exclusion: sum_k (-1)^k C(n, k) (n - k)!.
    """
    return sum(
        (-1) ** k * math.comb(n, k) * math.factorial(n - k)
        for k in range(n + 1)
    )


def matching_hats(n_hats: int = HATS) -> Fraction:
    """Probability that no owner gets their own hat back.

    A uniformly random return of n hats is a permutation. The event is a
    derangement, so the answer is !n / n!.
    """
    if n_hats < 1:
        raise ValueError(f"n_hats must be positive, got {n_hats}")
    return Fraction(_derangements(n_hats), math.factorial(n_hats))


def shared_birthday(n_people: int = BIRTHDAY_PEOPLE, days: int = DAYS_PER_YEAR) -> Fraction:
    """Probability that at least two of n people share a birthday.

    Assumptions: birthdays are independent and uniform over a 365-day year,
    with no leap day. The complement is a falling factorial, which is exact
    integer arithmetic before the division.
    """
    if n_people < 1:
        raise ValueError(f"n_people must be positive, got {n_people}")
    if days < 1:
        raise ValueError(f"days must be positive, got {days}")
    if n_people > days:
        return Fraction(1)

    distinct_assignments = math.prod(range(days - n_people + 1, days + 1))
    all_distinct = Fraction(distinct_assignments, days ** n_people)
    return 1 - all_distinct


def gamblers_ruin(
    win_probability: Fraction = RUIN_WIN_PROBABILITY,
    start: int = RUIN_START,
    target: int = RUIN_TARGET,
) -> Fraction:
    """Probability of reaching the target before ruin in a biased random walk.

    A bettor starts at integer wealth `start` and bets one unit per round at
    even odds, winning with probability p. The walk stops at 0 or `target`.
    For p != 1/2 the hitting probability is

        (1 - r**start) / (1 - r**target),   r = (1 - p) / p.

    At p = 1/2 the expression is 0/0 and the limit is start / target.
    """
    _check_probability(win_probability, "win_probability")
    if start < 1:
        raise ValueError(f"start must be at least 1, got {start}")
    if target <= start:
        raise ValueError(f"target must exceed start, got start={start}, target={target}")

    if win_probability == Fraction(1, 2):
        return Fraction(start, target)

    ratio = (1 - win_probability) / win_probability
    return (1 - ratio ** start) / (1 - ratio ** target)


def broken_stick() -> Fraction:
    """Probability that two independent uniform cuts form a triangle.

    Write the smaller cut as x and the larger as y. The three pieces are
    x, y - x, and 1 - y. They form a triangle exactly when every piece is
    shorter than 1/2, which is the region

        x < 1/2,  y > 1/2,  y - x < 1/2,

    a triangle of area 1/4 inside the unit square of cut pairs.
    """
    return Fraction(1, 4)


def points_in_semicircle(points: int = SEMICIRCLE_POINTS) -> Fraction:
    """Probability that n uniform points on a circle lie in some semicircle.

    For n independent uniform points the probability is n / 2**(n - 1).
    For n = 3 that is 3/4. The derivation fixes one point as the start of a
    clockwise scan; the remaining points must fall inside one half-circle,
    and the n events (one per candidate start) are disjoint almost surely.
    """
    if points < 1:
        raise ValueError(f"points must be positive, got {points}")
    return Fraction(points, 2 ** (points - 1))


def coupon_collector(coupons: int = COUPONS) -> Fraction:
    """Expected number of draws needed to see all n equally likely coupons.

    Linearity of expectation. While k distinct coupons have been seen, the
    waiting time for the next new one is geometric with success probability
    (n - k) / n, hence mean n / (n - k). Summing k = 0..n-1 gives n H_n.
    """
    if coupons < 1:
        raise ValueError(f"coupons must be positive, got {coupons}")
    return sum(
        (Fraction(coupons, k) for k in range(1, coupons + 1)),
        start=Fraction(0),
    )


def craps_pass_line() -> Fraction:
    """Probability that a standard craps pass-line bet wins.

    Come-out roll: 7 or 11 wins (8/36), 2, 3 or 12 loses (4/36). Any other
    total becomes the point. A point of t wins on t before 7, with
    probability ways(t) / (ways(t) + 6). Condition on each point and sum.
    """
    win = Fraction(8, 36)
    point_ways = ((4, 3), (5, 4), (6, 5), (8, 5), (9, 4), (10, 3))
    for _point, ways in point_ways:
        win += Fraction(ways, 36) * Fraction(ways, ways + 6)
    return win

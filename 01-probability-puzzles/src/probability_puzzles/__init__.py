"""Exact and simulated solutions to ten interview probability puzzles."""

from .exact import (
    broken_stick,
    coupon_collector,
    craps_pass_line,
    gamblers_ruin,
    matching_hats,
    monty_hall,
    points_in_semicircle,
    poker_flush,
    positive_test,
    shared_birthday,
)
from .simulate import (
    Estimate,
    simulate_broken_stick,
    simulate_coupon_collector,
    simulate_craps_pass_line,
    simulate_flush,
    simulate_gamblers_ruin,
    simulate_matching_hats,
    simulate_monty_hall,
    simulate_points_in_semicircle,
    simulate_positive_test,
    simulate_shared_birthday,
)

__version__ = "1.0.0"

__all__ = [
    "Estimate",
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

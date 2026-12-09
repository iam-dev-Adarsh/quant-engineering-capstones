"""Statistical acceptance tests for the ten exact answers.

Canonical rule: an exact answer passes when the simulated estimate differs
from it by at most three standard errors of the estimator. Each puzzle gets
one test. The seed is fixed in `simulate.DEFAULT_SEED`, so the suite is a
deterministic gate rather than a repeated experiment.
"""

from fractions import Fraction

from probability_puzzles import exact, simulate

TOLERANCE_IN_STANDARD_ERRORS = simulate.ACCEPTANCE_SIGMAS


def assert_within_three_standard_errors(exact_value: Fraction, estimate: simulate.Estimate) -> None:
    """Assert that the simulation agrees with the exact answer at 3 SE."""
    assert estimate.standard_error > 0.0, "a zero standard error cannot be tested"

    deviation = abs(float(exact_value) - estimate.value)
    tolerance = TOLERANCE_IN_STANDARD_ERRORS * estimate.standard_error
    assert deviation <= tolerance, (
        f"exact {float(exact_value):.6f}, simulated {estimate.value:.6f}, "
        f"deviation {deviation:.6f}, 3 SE {tolerance:.6f}, "
        f"SE {estimate.standard_error:.6f}, n {estimate.trials:,}"
    )


def test_poker_flush() -> None:
    assert_within_three_standard_errors(exact.poker_flush(), simulate.simulate_flush())


def test_positive_test() -> None:
    assert_within_three_standard_errors(
        exact.positive_test(),
        simulate.simulate_positive_test(),
    )


def test_monty_hall() -> None:
    assert_within_three_standard_errors(
        exact.monty_hall(),
        simulate.simulate_monty_hall(),
    )


def test_matching_hats() -> None:
    assert_within_three_standard_errors(
        exact.matching_hats(),
        simulate.simulate_matching_hats(),
    )


def test_shared_birthday() -> None:
    assert_within_three_standard_errors(
        exact.shared_birthday(),
        simulate.simulate_shared_birthday(),
    )


def test_gamblers_ruin() -> None:
    assert_within_three_standard_errors(
        exact.gamblers_ruin(),
        simulate.simulate_gamblers_ruin(),
    )


def test_broken_stick() -> None:
    assert_within_three_standard_errors(
        exact.broken_stick(),
        simulate.simulate_broken_stick(),
    )


def test_points_in_semicircle() -> None:
    assert_within_three_standard_errors(
        exact.points_in_semicircle(),
        simulate.simulate_points_in_semicircle(),
    )


def test_coupon_collector() -> None:
    assert_within_three_standard_errors(
        exact.coupon_collector(),
        simulate.simulate_coupon_collector(),
    )


def test_craps_pass_line() -> None:
    assert_within_three_standard_errors(
        exact.craps_pass_line(),
        simulate.simulate_craps_pass_line(),
    )

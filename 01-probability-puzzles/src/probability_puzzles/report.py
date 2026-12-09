"""Build the measured results table, the Kelly chart, and the acceptance gate.

Run directly:

    python -m probability_puzzles.report --check

The `--check` flag exits non-zero unless all ten exact answers sit within
three standard errors of their simulations and half Kelly finishes above
double Kelly. CI uses it as the last stage.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import exact, simulate
from .kelly import KellyRun, simulate_kelly

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = PROJECT_ROOT / "artifacts"
CHART_PATH = ARTIFACTS / "kelly_median_wealth.png"
RESULTS_PATH = ARTIFACTS / "results.md"

TOLERANCE_IN_STANDARD_ERRORS = simulate.ACCEPTANCE_SIGMAS


@dataclass(frozen=True, slots=True)
class Puzzle:
    """One puzzle, its exact solution, and its simulation."""

    title: str
    method: str
    solution: Callable[[], Fraction]
    simulator: Callable[..., simulate.Estimate]


@dataclass(frozen=True, slots=True)
class Measurement:
    """Exact answer, simulated estimate, and the standardized error."""

    puzzle: Puzzle
    exact: Fraction
    estimate: simulate.Estimate
    z_score: float

    @property
    def within_tolerance(self) -> bool:
        return abs(self.z_score) <= TOLERANCE_IN_STANDARD_ERRORS


PUZZLES: tuple[Puzzle, ...] = (
    Puzzle(
        "Poker flush",
        "Counting",
        exact.poker_flush,
        simulate.simulate_flush,
    ),
    Puzzle(
        "Positive test",
        "Bayes",
        exact.positive_test,
        simulate.simulate_positive_test,
    ),
    Puzzle(
        "Monty Hall",
        "Conditioning",
        exact.monty_hall,
        simulate.simulate_monty_hall,
    ),
    Puzzle(
        "Matching hats",
        "Inclusion-exclusion",
        exact.matching_hats,
        simulate.simulate_matching_hats,
    ),
    Puzzle(
        "Shared birthday",
        "Complement",
        exact.shared_birthday,
        simulate.simulate_shared_birthday,
    ),
    Puzzle(
        "Gambler's ruin",
        "First-step analysis",
        exact.gamblers_ruin,
        simulate.simulate_gamblers_ruin,
    ),
    Puzzle(
        "Broken stick",
        "Geometric probability",
        exact.broken_stick,
        simulate.simulate_broken_stick,
    ),
    Puzzle(
        "Semicircle",
        "Symmetry",
        exact.points_in_semicircle,
        simulate.simulate_points_in_semicircle,
    ),
    Puzzle(
        "Coupon collector",
        "Linearity of expectation",
        exact.coupon_collector,
        simulate.simulate_coupon_collector,
    ),
    Puzzle(
        "Craps pass line",
        "Conditioning",
        exact.craps_pass_line,
        simulate.simulate_craps_pass_line,
    ),
)


def measure_all(trials: int, seed: int) -> list[Measurement]:
    """Run every exact solution and its simulation."""
    measurements: list[Measurement] = []
    for puzzle in PUZZLES:
        answer = puzzle.solution()
        estimate = puzzle.simulator(trials=trials, seed=seed)
        if estimate.standard_error <= 0.0:
            raise RuntimeError(f"{puzzle.title}: zero standard error")
        z_score = (estimate.value - float(answer)) / estimate.standard_error
        measurements.append(
            Measurement(puzzle=puzzle, exact=answer, estimate=estimate, z_score=z_score)
        )
    return measurements


def _print_table(measurements: list[Measurement]) -> None:
    print(f"{'puzzle':<22}{'exact':>12}{'simulated':>12}{'SE':>11}{'z':>8}")
    print("-" * 65)
    for item in measurements:
        print(
            f"{item.puzzle.title:<22}"
            f"{float(item.exact):>12.6f}"
            f"{item.estimate.value:>12.6f}"
            f"{item.estimate.standard_error:>11.6f}"
            f"{item.z_score:>+8.2f}"
        )


def plot_kelly(run: KellyRun, path: Path) -> None:
    """Draw median wealth for the three staking rules on a log scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    colors = {
        "half": "#0f766e",
        "full": "#1d4ed8",
        "double": "#b91c1c",
    }

    figure, axes = plt.subplots(figsize=(9.4, 5.4))
    for label in ("double", "full", "half"):
        curve = run.medians[label]
        axes.plot(
            np.arange(curve.size),
            curve,
            color=colors[label],
            linewidth=2.0,
            label=(
                f"{label.title()} Kelly (f={run.bet_fractions[label]:.2f})"
                f" - {run.final_medians[label]:.2f}x"
            ),
        )

    axes.set_yscale("log")
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}x"))
    axes.axhline(1.0, color="#9ca3af", linewidth=0.9, linestyle=":")
    axes.set_xlim(0, run.bets)
    axes.set_xlabel("Bet number")
    axes.set_ylabel("Median wealth (multiple of starting bankroll, log scale)")
    axes.set_title(
        "Kelly sizing: median wealth after 1,000 even-money bets at p=0.55",
        loc="left",
        fontsize=12,
        pad=28,
    )
    axes.text(
        0.0,
        1.014,
        f"{run.bettors:,} bettors per curve; all three rules see the same coin flips",
        transform=axes.transAxes,
        fontsize=8.5,
        color="#4b5563",
        ha="left",
        va="bottom",
    )
    axes.grid(axis="y", alpha=0.25)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.legend(loc="upper left", frameon=False, fontsize=9)
    figure.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _write_results(measurements: list[Measurement], run: KellyRun) -> None:
    """Write the reproducible results document consumed by the README."""
    passed = sum(item.within_tolerance for item in measurements)
    largest = max(abs(item.z_score) for item in measurements)
    half = run.final_medians["half"]
    double = run.final_medians["double"]
    kelly_pass = half > double

    lines = [
        "# Measured results",
        "",
        f"Master seed: `{simulate.DEFAULT_SEED}`. Trials per puzzle: "
        f"`{measurements[0].estimate.trials:,}`. Exact answers are `Fraction` values "
        "in `src/probability_puzzles/exact.py`; this table shows their decimal form.",
        "",
        "## Exact versus simulated",
        "",
        "| # | Puzzle | Method | Exact | Simulated | SE | z |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for index, item in enumerate(measurements, start=1):
        lines.append(
            f"| {index} | {item.puzzle.title} | {item.puzzle.method} | "
            f"{float(item.exact):.6f} | {item.estimate.value:.6f} | "
            f"{item.estimate.standard_error:.6f} | {item.z_score:+.2f} |"
        )

    lines += [
        "",
        f"**{passed}/{len(measurements)}** estimates fall within "
        f"{TOLERANCE_IN_STANDARD_ERRORS:.0f} standard errors. "
        f"Largest absolute z-score: **{largest:.2f}**.",
        "",
        "## Kelly sizing",
        "",
        f"{run.bettors:,} bettors, {run.bets:,} even-money bets each, "
        f"win probability {run.win_probability:.2f}. Full Kelly is "
        f"f* = 2p - 1 = {run.kelly_fraction:.3f}.",
        "",
        "| Staking | Fraction | Final median wealth | Expected log growth per bet |",
        "|---|---:|---:|---:|",
    ]
    for label in ("half", "full", "double"):
        lines.append(
            f"| {label.title()} Kelly | {run.bet_fractions[label]:.3f} | "
            f"{run.final_medians[label]:.2f}x | {run.growth_rates[label]:+.5f} |"
        )

    lines += [
        "",
        f"**Check:** half Kelly ends at {half:.2f}x and double Kelly at {double:.2f}x. "
        f"{'PASS' if kelly_pass else 'FAIL'}.",
        "",
        "![Median wealth by staking rule](./kelly_median_wealth.png)",
        "",
    ]

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Explicit LF: the artifact is committed, so the platform default would make a
    # Windows run and a Linux CI run disagree on bytes even with identical content.
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _check(measurements: list[Measurement], run: KellyRun) -> bool:
    within = all(item.within_tolerance for item in measurements)
    kelly_ok = run.final_medians["half"] > run.final_medians["double"]
    return within and kelly_ok


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=simulate.DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=simulate.DEFAULT_SEED)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero unless every acceptance criterion holds",
    )
    args = parser.parse_args(argv)

    if args.trials < 1:
        parser.error("--trials must be positive")

    measurements = measure_all(args.trials, args.seed)
    run = simulate_kelly(seed=args.seed)

    plot_kelly(run, CHART_PATH)
    _write_results(measurements, run)

    _print_table(measurements)
    print()
    for label in ("half", "full", "double"):
        print(
            f"{label.title():>7} Kelly: final median {run.final_medians[label]:8.2f}x, "
            f"expected log growth {run.growth_rates[label]:+.5f} per bet"
        )

    within = sum(item.within_tolerance for item in measurements)
    passed = _check(measurements, run)
    print()
    print(f"within 3 SE: {within}/{len(measurements)}")
    print(
        "half Kelly above double Kelly: "
        f"{run.final_medians['half']:.2f}x vs {run.final_medians['double']:.2f}x"
    )
    print(f"wrote {CHART_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"wrote {RESULTS_PATH.relative_to(PROJECT_ROOT).as_posix()}")

    if args.check and not passed:
        print("acceptance check failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

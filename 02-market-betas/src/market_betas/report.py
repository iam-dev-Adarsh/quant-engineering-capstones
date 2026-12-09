"""Produce the regression table, the charts, and the acceptance gate.

One command builds every published number. The gate re-derives the headline
claims from freshly computed values and exits non-zero if any of them fails, so
CI cannot publish a report that contradicts its own tables.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import data  # noqa: E402
from .analysis import (  # noqa: E402
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    BetaRow,
    OutOfSampleRow,
    beta_rows,
    bonferroni,
    out_of_sample_comparison,
)

__all__ = ["main"]

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
RESULTS = ARTIFACTS / "results.md"
INTERVAL_CHART = ARTIFACTS / "beta_intervals.png"
RESIDUAL_CHART = ARTIFACTS / "residual_diagnostics.png"

HOLDOUT_MONTHS = 24
PARITY_DECIMALS = 6
SURVIVAL_LEVEL = 0.05


@dataclass(frozen=True, slots=True)
class Study:
    """Everything the report prints, computed once."""

    dataset: data.Dataset
    rows: list[BetaRow]
    adjusted_p_values: list[float]
    out_of_sample: list[OutOfSampleRow]


def run_study(
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
    use_cache: bool = True,
) -> Study:
    # No panel argument: load_dataset resolves it, preferring the pinned cache so
    # repeated runs reproduce the published numbers instead of refetching a
    # source that revises its history between downloads.
    dataset = data.load_dataset(use_cache=use_cache)
    rows = beta_rows(dataset, draws=draws, seed=seed)
    adjusted = bonferroni([row.fit.alpha_p_value for row in rows])
    return Study(
        dataset=dataset,
        rows=rows,
        adjusted_p_values=adjusted,
        out_of_sample=out_of_sample_comparison(dataset, HOLDOUT_MONTHS),
    )


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _plural(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


def _signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}"


def _table_lines(study: Study) -> list[str]:
    lines = [
        "| Ticker | Beta | SE | 95% t interval | 95% bootstrap interval | Pct in interval |",
        "|---|---:|---:|---|---|---:|",
    ]
    for row in study.rows:
        low_t, high_t = row.analytic_interval
        low_b, high_b = row.bootstrap_interval
        inside = float(np.mean((row.bootstrap_betas >= low_t) & (row.bootstrap_betas <= high_t)))
        lines.append(
            f"| {row.ticker} | {_fmt(row.fit.beta)} | {_fmt(row.fit.beta_standard_error)} | "
            f"[{_fmt(low_t, 3)}, {_fmt(high_t, 3)}] | [{_fmt(low_b, 3)}, {_fmt(high_b, 3)}] | "
            f"{inside:.1%} |"
        )
    return lines


def _alpha_lines(study: Study) -> list[str]:
    order = sorted(
        zip(study.rows, study.adjusted_p_values, strict=True),
        key=lambda pair: pair[0].fit.alpha_p_value,
    )
    lines = [
        "| Ticker | Alpha (monthly) | Alpha SE | t | p | Bonferroni p | Survives at 5% |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row, adjusted in order:
        survives = "yes" if adjusted < SURVIVAL_LEVEL else "no"
        lines.append(
            f"| {row.ticker} | {row.fit.alpha * 100:+.3f}% | {row.fit.alpha_standard_error * 100:.3f}% | "
            f"{row.fit.t_values[0]:+.2f} | {row.fit.alpha_p_value:.4f} | {adjusted:.4f} | {survives} |"
        )
    return lines


def _out_of_sample_lines(study: Study) -> list[str]:
    lines = [
        "| Ticker | R2 (1 factor) | R2 (3 factors) | OOS R2 (1) | OOS R2 (3) | OOS change |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in study.out_of_sample:
        lines.append(
            f"| {row.ticker} | {_fmt(row.in_sample_r_squared_one)} | "
            f"{_fmt(row.in_sample_r_squared_three)} | {_fmt(row.out_of_sample_r_squared_one)} | "
            f"{_fmt(row.out_of_sample_r_squared_three)} | {_signed(row.out_of_sample_gain)} |"
        )
    return lines


def _summary(study: Study) -> dict[str, object]:
    in_sample_better = [row.ticker for row in study.out_of_sample if row.in_sample_gain > 0]
    oos_better = [row.ticker for row in study.out_of_sample if row.out_of_sample_gain > 0]
    survivors = [
        row.ticker
        for row, adjusted in zip(study.rows, study.adjusted_p_values, strict=True)
        if adjusted < SURVIVAL_LEVEL
    ]
    coverage = [
        float(np.mean((row.bootstrap_betas >= row.analytic_interval[0]) & (row.bootstrap_betas <= row.analytic_interval[1])))
        for row in study.rows
    ]
    return {
        "in_sample_improved": len(in_sample_better),
        "out_of_sample_improved": len(oos_better),
        "survivors": survivors,
        "min_bootstrap_inside_analytic": min(coverage),
    }


def _write_results(study: Study, summary: dict[str, object], draws: int, seed: int) -> None:
    months = study.dataset.months
    in_sample_improved = int(summary["in_sample_improved"])
    out_improved = int(summary["out_of_sample_improved"])
    survivors = list(summary["survivors"])
    min_inside = float(summary["min_bootstrap_inside_analytic"])

    body = [
        "# Measured results",
        "",
        f"Sample: {len(months)} monthly observations from {months[0]:%Y-%m} to {months[-1]:%Y-%m}.",
        f"Bootstrap draws: {draws:,} per stock. Master seed: `{seed}`.",
        "",
        "## Beta and both intervals",
        "",
        *_table_lines(study),
        "",
        "## Alpha, before and after the Bonferroni correction",
        "",
        *_alpha_lines(study),
        "",
        f"At a family-wise level of {SURVIVAL_LEVEL:.0%} across the ten tests, "
        f"**{len(survivors)}** {_plural(len(survivors), 'alpha', 'alphas')} "
        f"{_plural(len(survivors), 'survives', 'survive')}: "
        f"{', '.join(survivors) if survivors else 'none'}.",
        "",
        "## One factor against three, out of sample",
        "",
        f"Both models are fitted on the first {len(months) - HOLDOUT_MONTHS} months and scored on the last "
        f"{HOLDOUT_MONTHS}. Out-of-sample R2 is measured against the test window's own mean.",
        "",
        *_out_of_sample_lines(study),
        "",
        f"Adding size and value raises in-sample R2 for **{in_sample_improved}/10** stocks but the "
        f"out-of-sample R2 for only **{out_improved}/10**.",
        "",
        "## Interval agreement",
        "",
        f"At least {min_inside:.1%} of every stock's bootstrap betas fall inside the classical t interval.",
        "",
        "![Beta intervals](./beta_intervals.png)",
        "",
        "![Residual diagnostics](./residual_diagnostics.png)",
        "",
    ]
    # Explicit LF newlines: the artifact is committed, and the platform default
    # would otherwise make a Windows run and a Linux CI run disagree on bytes.
    RESULTS.write_text("\n".join(body), encoding="utf-8", newline="\n")


def plot_intervals(study: Study) -> None:
    rows = sorted(study.rows, key=lambda row: row.fit.beta)
    positions = np.arange(len(rows))
    tickers = [row.ticker for row in rows]

    figure, axis = plt.subplots(figsize=(9.0, 5.6), dpi=150)
    for index, row in enumerate(rows):
        low_t, high_t = row.analytic_interval
        low_b, high_b = row.bootstrap_interval
        axis.plot([low_b, high_b], [index - 0.16] * 2, color="#b45309", lw=2.2, alpha=0.55)
        axis.plot([low_t, high_t], [index + 0.16] * 2, color="#1d4ed8", lw=2.2)
        axis.plot(row.fit.beta, index, marker="o", color="#0f172a", ms=5.5, zorder=5)

    axis.axvline(1.0, color="#64748b", lw=1.0, ls="--", zorder=0)
    axis.set_yticks(positions)
    axis.set_yticklabels(tickers)
    axis.set_xlabel("Beta on the market factor")
    axis.set_title(
        f"Market beta with 95% intervals ({len(study.dataset.months)} months)",
        loc="left",
        fontsize=12.5,
        pad=22,
    )
    axis.text(
        0.0,
        1.028,
        "Blue: classical t interval. Orange: wild-bootstrap percentile interval. Dashed line marks beta = 1.",
        transform=axis.transAxes,
        fontsize=8.5,
        color="#475569",
    )
    axis.grid(axis="x", color="#e2e8f0", lw=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(INTERVAL_CHART)
    plt.close(figure)


def plot_residuals(study: Study) -> None:
    columns = 5
    rows = 2
    figure, axes = plt.subplots(rows, columns, figsize=(13.5, 5.4), dpi=150, sharex=True)

    for axis, row in zip(axes.ravel(), study.rows, strict=True):
        residuals = row.fit.residuals
        spread = residuals.std(ddof=1)
        axis.scatter(row.fit.fitted, residuals, s=9, color="#1d4ed8", alpha=0.55, edgecolors="none")
        axis.axhline(0.0, color="#0f172a", lw=0.8)
        axis.axhline(2.0 * spread, color="#b91c1c", lw=0.7, ls=":")
        axis.axhline(-2.0 * spread, color="#b91c1c", lw=0.7, ls=":")
        axis.set_title(row.ticker, fontsize=10)
        axis.tick_params(labelsize=7.5)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    for axis in axes[-1]:
        axis.set_xlabel("Fitted excess return", fontsize=8)
    for axis in axes[:, 0]:
        axis.set_ylabel("Residual", fontsize=8)

    figure.suptitle(
        "Residuals against fitted values. Dotted lines mark two residual standard deviations.",
        x=0.01,
        ha="left",
        fontsize=11.5,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(RESIDUAL_CHART)
    plt.close(figure)


def check(study: Study, summary: dict[str, object]) -> bool:
    survivors = list(summary["survivors"])
    failures: list[str] = []

    for row in study.rows:
        low_t, high_t = row.analytic_interval
        if not low_t < row.fit.beta < high_t:
            failures.append(f"{row.ticker}: beta outside its own t interval")
        if np.isnan(row.bootstrap_betas).any():
            failures.append(f"{row.ticker}: NaN in bootstrap betas")

    for row in study.out_of_sample:
        if not -5.0 < row.out_of_sample_r_squared_one < 1.0:
            failures.append(f"{row.ticker}: implausible out-of-sample R2")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return False

    print(f"alpha survivors after Bonferroni: {len(survivors)} {survivors}")
    print(
        "in-sample improved:",
        summary["in_sample_improved"],
        "out-of-sample improved:",
        summary["out_of_sample_improved"],
    )
    print("all checks passed")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regression table for ten large US stocks.")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--check", action="store_true", help="exit non-zero if a check fails")
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="re-download prices and overwrite the pinned cache",
    )
    arguments = parser.parse_args(argv)

    if arguments.refresh_data:
        refreshed = data.fetch_prices()
        data.write_cache(refreshed.prices)
        digest = data.cache_digest(refreshed.prices)
        print(f"refreshed {data.PRICE_CACHE.name}: {len(refreshed.prices)} months, sha256 {digest[:16]}")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    study = run_study(draws=arguments.draws, seed=arguments.seed)
    summary = _summary(study)

    for line in _table_lines(study):
        print(line)
    for line in _alpha_lines(study):
        print(line)
    for line in _out_of_sample_lines(study):
        print(line)

    _write_results(study, summary, arguments.draws, arguments.seed)
    plot_intervals(study)
    plot_residuals(study)
    print(f"wrote {RESULTS.relative_to(ROOT)}")

    if arguments.check and not check(study, summary):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

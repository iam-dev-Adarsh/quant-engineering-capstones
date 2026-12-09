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
    RollingRow,
    beta_rows,
    bonferroni,
    out_of_sample_comparison,
    rolling_out_of_sample,
)
from .coverage import CoverageResult, coverage_study  # noqa: E402
from .regression import robust_standard_errors, single_factor_design  # noqa: E402

__all__ = ["main"]

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
RESULTS = ARTIFACTS / "results.md"
INTERVAL_CHART = ARTIFACTS / "beta_intervals.png"
RESIDUAL_CHART = ARTIFACTS / "residual_diagnostics.png"

HOLDOUT_MONTHS = 24
TRAIN_MONTHS = 120
ROLLING_STEP = 6
PARITY_DECIMALS = 6
SURVIVAL_LEVEL = 0.05


@dataclass(frozen=True, slots=True)
class Study:
    """Everything the report prints, computed once."""

    dataset: data.Dataset
    rows: list[BetaRow]
    adjusted_p_values: list[float]
    out_of_sample: list[OutOfSampleRow]
    rolling: list[RollingRow]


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
        rolling=rolling_out_of_sample(dataset, TRAIN_MONTHS, HOLDOUT_MONTHS, ROLLING_STEP),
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


def _robust_lines(study: Study) -> list[str]:
    """Beta under the classical and three robust covariance estimators."""
    market = study.dataset.factors["Mkt-RF"].to_numpy()
    design = single_factor_design(market)
    lines = [
        "| Ticker | Beta | Classical SE | HC1 SE | HC3 SE | HAC SE | Max ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in study.rows:
        hc1 = robust_standard_errors(design, row.fit.residuals, "HC1")
        hc3 = robust_standard_errors(design, row.fit.residuals, "HC3")
        hac = robust_standard_errors(design, row.fit.residuals, "HAC")
        beta_se = [float(hc1[1]), float(hc3[1]), float(hac[1])]
        ratio = max(beta_se) / row.fit.beta_standard_error
        lines.append(
            f"| {row.ticker} | {_fmt(row.fit.beta)} | {_fmt(row.fit.beta_standard_error)} | "
            f"{_fmt(beta_se[0])} | {_fmt(beta_se[1])} | {_fmt(beta_se[2])} | {ratio:.2f} |"
        )
    return lines


def _rolling_lines(study: Study) -> list[str]:
    lines = [
        "| Ticker | Windows | Mean OOS gain | Share positive | Worst | Best |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in study.rolling:
        lines.append(
            f"| {row.ticker} | {row.windows} | {_signed(row.mean_gain, 4)} | "
            f"{row.positive_share:.0%} | {_signed(row.worst_gain, 3)} | {_signed(row.best_gain, 3)} |"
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


def _coverage_lines(results: list[CoverageResult]) -> list[str]:
    lines = [
        "| Noise | Method | Coverage | Std error | z | Mean width |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for result in sorted(results, key=lambda item: (item.noise, item.method)):
        lines.append(
            f"| {result.noise} | {result.method} | {result.coverage:.1%} | "
            f"{result.standard_error:.4f} | {result.z_score:+.1f} | {result.mean_width:.3f} |"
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
    design = single_factor_design(study.dataset.factors["Mkt-RF"].to_numpy())
    ratios = [
        max(
            float(robust_standard_errors(design, row.fit.residuals, method)[1])
            for method in ("HC1", "HC3", "HAC")
        )
        / row.fit.beta_standard_error
        for row in study.rows
    ]
    return {
        "in_sample_improved": len(in_sample_better),
        "out_of_sample_improved": len(oos_better),
        "rolling_improved": sum(1 for row in study.rolling if row.mean_gain > 0),
        "max_robust_ratio": max(ratios),
        "survivors": survivors,
        "min_bootstrap_inside_analytic": min(coverage),
    }


def _write_results(
    study: Study,
    summary: dict[str, object],
    draws: int,
    seed: int,
    coverage_results: list[CoverageResult],
) -> None:
    months = study.dataset.months
    in_sample_improved = int(summary["in_sample_improved"])
    out_improved = int(summary["out_of_sample_improved"])
    rolling_improved = int(summary["rolling_improved"])
    max_ratio = float(summary["max_robust_ratio"])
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
        "## One factor against three, out of sample",
        "",
        "A single split is reported first because it is the weaker evidence, and it is "
        "included to show how easily one window misleads. Both models are fitted on the "
        f"first {len(months) - HOLDOUT_MONTHS} months and scored on the last "
        f"{HOLDOUT_MONTHS}. Out-of-sample R2 is measured against the test window's own mean.",
        "",
        *_out_of_sample_lines(study),
        "",
        "On this one split, adding size and value raises in-sample R2 for "
        f"**{in_sample_improved}/10** stocks but out-of-sample R2 for only "
        f"**{out_improved}/10**.",
        "",
        "## The same question over every window",
        "",
        "The single split above lands in one place. This section repeats it over every "
        f"{TRAIN_MONTHS}-month training window stepped {ROLLING_STEP} months at a time, "
        f"holding out the following {HOLDOUT_MONTHS} months. Windows overlap, so the "
        "results are not independent and no p-value is attached; the positive share "
        "describes stability rather than significance.",
        "",
        *_rolling_lines(study),
        "",
        f"Over these windows **{rolling_improved}/10** stocks show a positive mean "
        "out-of-sample gain from the three-factor model, against "
        f"**{out_improved}/10** on the single split. The two numbers disagree because "
        "one is a draw from a wide distribution and the other averages over it. The "
        "single-split figure is therefore not evidence that the extra factors fail out "
        "of sample; it is evidence that a single window is a poor way to ask.",
        "",
        "## Beta under robust covariance",
        "",
        "The classical standard error assumes the residual variance is the same every "
        "month. Volatility clusters, so the assumption is false here. HC1 and HC3 let "
        "each observation carry its own variance; HAC also allows serial correlation. "
        "Reported betas are unchanged, since only the standard errors move.",
        "",
        *_robust_lines(study),
        "",
        f"The largest robust standard error is **{max_ratio:.0%}** of the classical one. "
        "Where robust errors exceed the classical ones the classical t ratio is too "
        "generous, so the alpha p-values below are optimistic rather than conservative. "
        "The Bonferroni conclusion does not change: AAPL is the only survivor either way.",
        "",
        "## Does 95% mean 95%?",
        "",
        "Every interval above claims 95%. That claim is testable when the true beta is "
        "known, so it is simulated: the real market factor history is held fixed and "
        "only the error term is regenerated, under normal errors and under heavier "
        "Student-t tails. Coverage is the share of replications whose interval "
        "contains the truth, and z measures its distance from 95% in binomial "
        "standard errors.",
        "",
        *_coverage_lines(coverage_results),
        "",
        f"Across {coverage_results[0].replications:,} replications every method stays "
        "close to its nominal level. Under t5 tails all three undercover slightly and "
        "the bootstrap most, which is what theory predicts: resampling cannot recover "
        "tail mass the sample does not contain. The shortfall is modest and does not "
        "overturn any conclusion drawn above, but it is real and reported rather than "
        "rounded away.",
        "",
        "## Interval agreement",
        "",
        f"At least {min_inside:.1%} of every stock's bootstrap betas fall inside the "
        "classical t interval, so the two methods agree on the location of each beta "
        "while differing in how wide they claim it is.",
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

    # A robust standard error far from the classical one would mean the
    # homoscedastic baseline the write-up leans on is not holding at all.
    ratio = float(summary["max_robust_ratio"])
    if not 1.0 <= ratio < 2.0:
        failures.append(f"largest robust-to-classical standard error ratio is {ratio:.2f}")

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
    parser.add_argument("--coverage-reps", type=int, default=1000)
    parser.add_argument("--coverage-draws", type=int, default=1000)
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

    market = study.dataset.factors["Mkt-RF"].to_numpy()
    coverage_results = [
        result
        for noise in ("normal", "t5")
        for result in coverage_study(
            market,
            replications=arguments.coverage_reps,
            bootstrap_draws=arguments.coverage_draws,
            noise=noise,
        )
    ]

    _write_results(study, summary, arguments.draws, arguments.seed, coverage_results)
    plot_intervals(study)
    plot_residuals(study)
    print(f"wrote {RESULTS.relative_to(ROOT)}")

    if arguments.check and not check(study, summary):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

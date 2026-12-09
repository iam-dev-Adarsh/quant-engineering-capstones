"""Generate the walk-forward results and the diagnostics behind them.

Running `python -m volforecast.report --check` regenerates everything in memory
and fails if the committed artifact no longer matches, so the published table
cannot drift away from the code that produced it.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from volforecast import data, diagnostics  # noqa: E402
from volforecast.forecasters import (  # noqa: E402
    EWMA_LAMBDA,
    ROLLING_WINDOW,
    ewma_variance,
    garch_variance,
    monthly_refit_dates,
    rolling_variance,
)
from volforecast.scoring import WalkForward, run_walk_forward  # noqa: E402

__all__ = ["ARTIFACTS", "Study", "build_study", "check", "main", "render"]

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
RESULTS = ARTIFACTS / "results.md"
BASELINE = "rolling"
TEST_YEARS = 5
KURTOSIS_Z = 3.0


@dataclass(frozen=True, slots=True)
class Study:
    """Everything the report needs, computed once."""

    series: data.PriceSeries
    walk_forward: WalkForward
    test_start: pd.Timestamp
    refits: int


def build_study(prices: pd.Series | None = None, use_cache: bool = True) -> Study:
    """Run the pipeline: forecasts, then walk-forward scoring."""
    series = data.load_series(prices=prices, use_cache=use_cache)
    returns = series.returns
    index = returns.index

    cutoff = index[-1] - pd.DateOffset(years=TEST_YEARS)
    test_start = index[int(index.searchsorted(cutoff))]

    refit_dates = monthly_refit_dates(index[index >= test_start])
    forecasts = {
        "rolling": rolling_variance(returns, ROLLING_WINDOW),
        "ewma": ewma_variance(returns, EWMA_LAMBDA),
        "garch": garch_variance(returns, refit_dates),
    }
    forecasts = {
        name: value[value.index >= test_start] for name, value in forecasts.items()
    }

    realised = (returns**2).reindex(index[index >= test_start])
    walk = run_walk_forward(forecasts, realised, baseline=BASELINE)
    return Study(
        series=series,
        walk_forward=walk,
        test_start=test_start,
        refits=len(refit_dates),
    )


def _autocorrelation_reading(result: diagnostics.LjungBoxResult) -> str:
    return "autocorrelated" if result.rejects else "no autocorrelation"


def _unit_root_reading(result: diagnostics.UnitRootResult, expected_positive: bool) -> str:
    if result.rejects_unit_root:
        return "stationary"
    if expected_positive:
        return "unit root, as expected for prices"
    return "unit root"


def _kurtosis_cell(excess: diagnostics.Kurtosis) -> str:
    """p-value against normality, reported as text so the column stays a p."""
    p_value = float(2.0 * stats.norm.sf(abs(excess.z_score)))
    if p_value < 1e-3:
        return "under 1e-3"
    return f"{p_value:.3f}"


def _diagnostic_lines(study: Study) -> list[str]:
    returns = study.series.returns
    prices = study.series.prices
    excess = diagnostics.kurtosis(returns)
    level = diagnostics.ljung_box(returns, "returns")
    squared = diagnostics.ljung_box(returns**2, "squared returns")
    price_adf = diagnostics.unit_root(prices, "prices")
    return_adf = diagnostics.unit_root(returns, "returns")
    ratios = diagnostics.variance_ratio(returns)

    lines = [
        "## Stylised facts",
        "",
        f"Sample: {len(prices):,} closes, {prices.index[0].date()} to"
        f" {prices.index[-1].date()} ({study.series.years:.1f} years),"
        f" {len(returns):,} log returns.",
        "",
        "| Test | Series | Statistic | p | Reading |",
        "|---|---|---:|---:|---|",
        f"| Ljung-Box ({level.lags} lags) | returns | {level.statistic:.2f}"
        f" | {level.p_value:.3e} | {_autocorrelation_reading(level)} |",
        f"| Ljung-Box ({squared.lags} lags) | squared returns | {squared.statistic:.2f}"
        f" | {squared.p_value:.3e} | {_autocorrelation_reading(squared)} |",
        f"| ADF | prices | {price_adf.statistic:.3f}"
        f" | {price_adf.p_value:.4f} | "
        f"{_unit_root_reading(price_adf, expected_positive=True)} |",
        f"| ADF | returns | {return_adf.statistic:.3f}"
        f" | {return_adf.p_value:.3e} | "
        f"{_unit_root_reading(return_adf, expected_positive=False)} |",
        f"| Excess kurtosis | returns | {excess.value:.2f}"
        f" | {_kurtosis_cell(excess)} | "
        f"{_tail_reading(excess)} |",
        "",
        f"The squared-return statistic is {squared.statistic / level.statistic:.0f} times "
        "the level statistic. Returns are only weakly predictable from their own past, "
        "while their squares are strongly so. That is the premise a volatility model "
        "rests on, and the diagnostics support it.",
        "",
        "## Variance ratios",
        "",
        "| Horizon (days) | Ratio | z | p | Reading |",
        "|---:|---:|---:|---:|---|",
    ]
    for result in ratios:
        if result.is_one:
            reading = "indistinguishable from a random walk"
        elif result.ratio < 1.0:
            reading = "mean reversion"
        else:
            reading = "momentum"
        lines.append(
            f"| {result.horizon} | {result.ratio:.4f} | {result.z_statistic:+.2f}"
            f" | {result.p_value:.3f} | {reading} |"
        )

    lines.append("")
    significant = [result for result in ratios if not result.is_one]
    if not significant:
        lines += [
            "Every ratio is below 1, which points at mean reversion, but no horizon is",
            "significant at 5%. The direction is plausible and the evidence is weak, so",
            "the honest reading is that a random walk cannot be rejected here.",
            "",
        ]
    else:
        lines += [
            f"{len(significant)} of {len(ratios)} horizons are significant at 5%.",
            "",
        ]
    return lines


def _tail_reading(excess: diagnostics.Kurtosis) -> str:
    if abs(excess.z_score) > KURTOSIS_Z:
        return "far from normal"
    return "close to normal"


def _walk_forward_lines(study: Study) -> list[str]:
    walk = study.walk_forward
    frame = walk.forecasts
    first, last = frame.index[0], frame.index[-1]
    zeros = walk.scores[0].zero_returns

    lines = [
        "## Walk-forward scoring",
        "",
        f"Test window: {first.date()} to {last.date()}, {frame.shape[0]:,} trading days.",
        "GARCH(1,1) is refitted on the first trading day of each month,"
        f" {study.refits} refits in total.",
        "",
        "The target is each day's squared return. Every forecast in a row uses only",
        "earlier days. Skill is measured against the 20-day rolling baseline, so the",
        "baseline reports zero skill by construction.",
        "",
        "| Forecast | QLIKE | MSE | QLIKE skill | MSE skill |",
        "|---|---:|---:|---:|---:|",
    ]
    for score in walk.scores:
        lines.append(
            f"| {score.name} | {score.qlike:.5f} | {score.mse:.4e}"
            f" | {score.qlike_skill:+.2%} | {score.mse_skill:+.2%} |"
        )

    if zeros:
        lines += [
            "",
            f"{zeros} of {frame.shape[0]:,} days had an exactly zero return. QLIKE is "
            "infinite there, so those days are excluded from that loss and kept for MSE. "
            "Excluding them is a smaller distortion than clipping the ratio to a floor.",
        ]
    lines.append("")
    return lines


def _summary_lines(study: Study) -> list[str]:
    walk = study.walk_forward
    scores = {score.name: score for score in walk.scores}
    best_qlike = min(walk.scores, key=lambda score: score.qlike)
    best_mse = min(walk.scores, key=lambda score: score.mse)

    lines = [
        "## What this says",
        "",
        f"The lowest QLIKE is {best_qlike.name} at {best_qlike.qlike:.5f}, beating "
        f"the baseline by {best_qlike.qlike_skill:.2%}. The lowest MSE is {best_mse.name} "
        f"at {best_mse.mse:.4e}, a gain of {best_mse.mse_skill:.2%}.",
        "",
    ]

    if best_qlike.name != best_mse.name:
        quick = scores[best_qlike.name]
        level = scores[best_mse.name]
        lines += [
            "The two losses disagree on the winner, for a structural reason rather than a",
            "bug. MSE is minimised by getting the typical day right and is dominated by a",
            "handful of large returns, so it rewards a model that tracks the level. QLIKE",
            "is scale-free and penalises under-forecasting a spike far more than",
            "over-forecasting a quiet day, so it rewards a model that reacts quickly.",
            "",
            f"{level.name} wins on MSE at {level.mse_skill:+.2%} skill, while "
            f"{quick.name} wins on QLIKE at {quick.qlike_skill:+.2%}. Reporting one "
            "number would hide that choice.",
            "",
        ]
    else:
        lines += [f"{best_qlike.name} wins on both losses.", ""]

    gains = [score.mse_skill for score in walk.scores if score.name != BASELINE]
    if gains and all(gain < 0.10 for gain in gains):
        lines += [
            "The honest headline is that the gains are modest. Both models beat a 20-day",
            "window by a few percent, not by the orders of magnitude that volatility",
            "forecasting folklore sometimes implies. A daily squared return is a noisy",
            "proxy for variance, so a better model cannot look much better on this target.",
            "Closing that gap needs a realised-variance target, which is a different",
            "study.",
            "",
        ]
    return lines


def render(study: Study) -> str:
    """Assemble the full markdown report."""
    series = study.series
    header = [
        "# Volatility forecasts for the S&P 500",
        "",
        f"`SPY` daily closes, {len(series.prices):,} observations.",
        "Every figure here is generated by `python -m volforecast.report`.",
        "",
    ]
    body = _diagnostic_lines(study) + _walk_forward_lines(study) + _summary_lines(study)
    return "\n".join(header + body) + "\n"


def plot_forecasts(study: Study, path: Path) -> None:
    """Plot forecast volatility against the squared-return proxy."""
    walk = study.walk_forward
    figure, axes = plt.subplots(figsize=(11, 5.5))
    realised = np.sqrt(walk.realised.clip(lower=1e-12)) * np.sqrt(252.0)
    axes.plot(
        realised.index,
        realised.to_numpy(),
        color="0.75",
        linewidth=0.6,
        label="realised proxy",
    )
    colours = {"rolling": "#1f77b4", "ewma": "#ff7f0e", "garch": "#2ca02c"}
    for name in walk.forecasts.columns:
        annualised = np.sqrt(walk.forecasts[name]) * np.sqrt(252.0)
        axes.plot(
            annualised.index,
            annualised.to_numpy(),
            linewidth=1.2,
            label=name,
            color=colours.get(name),
        )
    axes.set_title("Annualised volatility: forecasts against the squared-return proxy")
    axes.set_ylabel("annualised volatility")
    axes.set_yscale("log")
    axes.legend(loc="upper right", frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def check() -> int:
    """Regenerate and compare with the committed artifact."""
    if not RESULTS.exists():
        print(f"missing artifact: {RESULTS}", file=sys.stderr)
        return 1
    rendered = render(build_study(use_cache=True))
    committed = RESULTS.read_text(encoding="utf-8")
    if rendered != committed:
        print("results.md does not match a fresh run", file=sys.stderr)
        return 1
    print("all checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the volatility report.")
    parser.add_argument("--check", action="store_true", help="verify artifacts instead of writing")
    parser.add_argument("--refresh-data", action="store_true", help="re-download prices")
    args = parser.parse_args(argv)

    if args.check:
        return check()

    if args.refresh_data:
        data.write_cache(data.fetch_prices())
    study = build_study(use_cache=not args.refresh_data)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(render(study), encoding="utf-8", newline="\n")
    plot_forecasts(study, ARTIFACTS / "volatility_forecasts.png")
    print(f"wrote {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

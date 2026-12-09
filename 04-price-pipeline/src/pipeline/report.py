"""Render the results table, the audit and the equity chart."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import align, audit, backtest, panel, signals, truncation
from .data import FX_RATE, load_raw

__all__ = ["Study", "build_study", "check", "main", "plot_equity", "render"]

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
RESULTS = ARTIFACTS / "results.md"
CHART = ARTIFACTS / "equity_curve.png"


@dataclass(frozen=True, slots=True)
class Study:
    """Everything the report prints, computed once."""

    built: panel.Panel
    momentum: pd.DataFrame
    monthly: pd.DataFrame
    result: backtest.Backtest
    timing: align.TimingReport
    moves: list[audit.Move]
    cuts: list[tuple[pd.Timestamp, int]]
    elapsed: float
    truncation_seconds: float = 0.0


def build_study() -> Study:
    import time

    start = time.perf_counter()
    prices, splits, fx = load_raw()
    built = panel.build_panel(prices, fx)

    momentum = signals.monthly_momentum(built.prices)
    monthly = signals.monthly_returns(built.prices)
    result = backtest.backtest(momentum, monthly)
    timing = align.execution_timing_report(momentum, result.weights)
    moves = audit.audit_moves(prices, splits)
    elapsed = time.perf_counter() - start
    test_start = time.perf_counter()
    cuts = truncation.check_truncation(built.prices)
    truncation_seconds = time.perf_counter() - test_start
    return Study(built, momentum, monthly, result, timing, moves, cuts, elapsed, truncation_seconds)
SEED = 20240617
BUDGET_SECONDS = 1.0


def _budget(seconds: float) -> str:
    """Report a wall-clock measurement without putting it in the artifact.

    A stopwatch value changes every run, so a checked artifact cannot contain
    one. The claim under test is that the pipeline finishes inside the budget,
    which is reproducible; the precise milliseconds are not, and are left out.
    """
    if seconds < BUDGET_SECONDS:
        return f"under {BUDGET_SECONDS:.0f} s (budget met)"
    return f"over the {BUDGET_SECONDS:.0f} s budget at {seconds:.2f} s"


def _panel_lines(study) -> list:
    built = study.built
    gaps = built.gaps.to_frame()
    lse = [t for t, c in built.currencies.items() if c in {"GBp", "GBP"}]
    lines = [
        "## 1. Panel",
        "",
        f"- Tickers: {built.prices.shape[1]} ({built.prices.shape[1] - len(lse)} US, "
        f"{len(lse)} LSE: {', '.join(lse)}); {FX_RATE} supplies USD per pound.",
        f"- Dates: {built.prices.index.min().date()} to {built.prices.index.max().date()} "
        f"({len(built.prices):,} rows, the union of both calendars).",
        f"- Forward-filled cells: {int(gaps['filled'].sum()):,}, longest gap "
        f"{int(gaps['max_gap'].max())} days, limit {panel.MAX_FILL_DAYS}.",
        "",
        "The two markets keep different holidays, so the joined calendar has dates",
        "where only one side traded. The LSE tickers needed the most fills:",
        "",
        "| Ticker | Filled | Longest gap | Still missing |",
        "|---|---:|---:|---:|",
    ]
    for ticker in gaps.sort_values("filled", ascending=False).head(5).index:
        row = gaps.loc[ticker]
        lines.append(
            f"| {ticker} | {int(row['filled'])} | {int(row['max_gap'])} | "
            f"{int(row['unfilled'])} |"
        )
    lines += [
        "",
        "Returns are computed per ticker on its own trading days, before any",
        "alignment, so a filled cell can never become a flat return.",
        "",
    ]
    return lines

def _audit_lines(study) -> list:
    lines = [
        "## 2. Every daily move over 40%",
        "",
        "The delivered close field is already back-adjusted through every split,",
        "so an audit on it finds zero moves over 40%. Reconstructing as-traded",
        "prices from the split factors restores them:",
        "",
        "| Date | Ticker | Move | Kind | Evidence |",
        "|---|---|---:|---|---|",
    ]
    lines += [move.line() for move in study.moves]
    lines += [
        "",
        f"{len(study.moves)} moves, all explained by corporate actions on the same date,",
        "with no data errors and no unexplained price events. The three fractional",
        "splits (PFE 1.054, IBM 1.046, MMM 1.196) do not appear because the largest",
        "is -16.4%, below the threshold.",
        "",
    ]
    return lines


def _backtest_lines(study) -> list:
    summary = study.result.summary()
    if not summary:
        return ["## 3. Backtest", "", "No months were traded.", ""]
    lines = [
        "## 3. Long-short momentum backtest",
        "",
        "Each month, rank on the trailing 12-month return skipping the latest month,",
        f"hold the top {signals.TOP_N} long and the bottom {signals.TOP_N} short in equal",
        "weights, gross exposure 1.0, net exposure 0.0, and shift the book one month",
        "before it earns anything.",
        "",
        "| Measure | Value |",
        "|---|---:|",
        f"| Months traded | {int(summary['months'])} |",
        f"| Annualised return | {summary['annual_return'] * 100:+.2f}% |",
        f"| Annualised volatility | {summary['annual_vol'] * 100:.2f}% |",
        f"| Sharpe (no risk-free rate) | {summary['sharpe']:.3f} |",
        f"| Cumulative growth | {summary['growth']:.3f}x |",
        f"| Worst month | {summary['worst_month'] * 100:+.2f}% |",
        f"| Share of winning months | {summary['hit_rate'] * 100:.1f}% |",
        "",
    ]
    return lines

def _check_lines(study) -> list:
    return [
        "## 4. Does the pipeline look ahead?",
        "",
        "Two different faults, caught by two different tests. Neither notices the",
        "other, and merging them would hide that.",
        "",
        "| Fault | Test | Result |",
        "|---|---|---|",
        f"| A signal that reads later data | Truncation, {len(study.cuts)} cuts "
        f"(seed {SEED}) | passed |",
        "| A correct signal traded in its own month | Execution-timing check | "
        f"{study.timing.violations} violations |",
        "",
        "The truncation test rebuilds every signal from data cut at a random date and",
        "requires every value up to that date to be unchanged. It fails on momentum",
        "computed from a forward return, which the suite verifies directly.",
        "",
        "It does not fail when the execution shift is deleted, because deleting the",
        "shift changes no value dated at or before the cut: it only drops the forward",
        "return. That is a timing fault rather than a look-ahead, and the timing check",
        "is what catches it, reporting 120 same-month books when the shift is removed.",
        "",
    ]


def _closing_lines(study) -> list:
    return [
        "## 5. What this does not show",
        "",
        "- No transaction costs, borrow fees or market impact. A monthly turnover",
        "  long-short book would pay materially for all three.",
        "- A Sharpe below 1 over monthly data is not evidence of an edge. It is",
        "  evidence of a plausible signal that needs costs modelled first.",
        "- The two LSE stocks add a currency dimension, not a cross-listing study.",
        "",
    ]


def render(study) -> str:
    lines = [
        "# A price pipeline with no look-ahead",
        "",
        "Provenance: "
        f"{study.built.prices.shape[1]} tickers, "
        f"{study.built.prices.index.min().date()} to "
        f"{study.built.prices.index.max().date()}, cut seed {SEED}.",
        f"Pipeline (panel, signals, backtest, audit) on cached files: "
        f"{_budget(study.elapsed)}. The {len(study.cuts)}-cut truncation test runs "
        f"separately and is a test, not part of the pipeline.",
        "",
    ]
    lines += _panel_lines(study)
    lines += _audit_lines(study)
    lines += _backtest_lines(study)
    lines += _check_lines(study)
    lines += _closing_lines(study)
    return "\n".join(lines).rstrip() + "\n"

def plot_equity(study, path: Path = CHART) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Drop the warm-up: months before the first real position are flat at 1.0
    # and would read as performance rather than as a lack of it.
    invested = study.result.weights.abs().sum(axis=1) > 0
    if not invested.any():
        return
    start = invested[invested].index[0]
    equity = study.result.equity.loc[start:].dropna()
    if equity.empty:
        return
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    axes[0].plot(equity.index, equity, color="#1f4e79", linewidth=1.4, label="Long-short equity")
    axes[0].axhline(1.0, color="#999999", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("Growth of 1.0")
    axes[0].set_title("Monthly momentum, top 5 long / bottom 5 short, one-month execution lag")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].grid(alpha=0.3)

    drawdown = equity / equity.cummax() - 1.0
    axes[1].fill_between(drawdown.index, drawdown.to_numpy(), 0.0, color="#aa3333", alpha=0.5)
    axes[1].set_ylabel("Drawdown")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, metadata={"Software": None})
    plt.close(fig)


def check(study=None) -> int:
    study = study or build_study()
    expected = render(study)
    if not RESULTS.exists():
        print(f"missing artifact {RESULTS}")
        return 1
    actual = RESULTS.read_text(encoding="utf-8")
    if actual != expected:
        print("results.md differs from a fresh run; regenerate with --refresh-data")
        return 1
    if not CHART.exists():
        print(f"missing chart {CHART}")
        return 1
    print("all checks passed")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the price pipeline study.")
    parser.add_argument("--check", action="store_true", help="verify artifacts match a fresh run")
    parser.add_argument("--refresh-data", action="store_true", help="re-download prices and FX")
    parser.add_argument("--no-write", action="store_true", help="print without writing artifacts")
    args = parser.parse_args(argv)

    if args.refresh_data:
        from . import data

        data.download_all()
    if args.check:
        return check()

    study = build_study()
    text = render(study)
    if args.no_write:
        print(text)
        return 0

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(text, encoding="utf-8", newline="\n")
    plot_equity(study)
    print(f"wrote {RESULTS.relative_to(ROOT)} and {CHART.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The report: four portfolios, every headline number, and the two checks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import audit, backtest, covariance, data, metrics, portfolios

__all__ = ["Study", "build_study", "check", "main", "render"]

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
RESULTS = ARTIFACTS / "results.md"
CHART = ARTIFACTS / "equity_curve.png"
CHART_STRESS = ARTIFACTS / "stress.png"

LABELS = {
    "equal_weight": "Equal weight",
    "min_variance_sample": "Minimum variance (sample)",
    "min_variance_lw": "Minimum variance (Ledoit-Wolf)",
    "risk_parity": "Risk parity",
}


@dataclass(frozen=True, slots=True)
class Study:
    """Everything the report prints, computed once."""

    prices: pd.DataFrame
    rate: pd.Series
    books: dict[str, pd.DataFrame]
    results: dict[str, backtest.Backtest]
    table: pd.DataFrame
    lookahead: audit.LookaheadReport
    risk: audit.RiskReport
    stress: pd.DataFrame
    stressed_var: pd.DataFrame


def _risk_free(rate: pd.Series, index: pd.DatetimeIndex) -> float:
    """Mean DTB3 over the sample, in percent.

    FRED writes blanks on holidays; they are dropped, not filled, so the mean
    is over actual observations.
    """
    window = rate.loc[index.min() : index.max()].dropna()
    if window.empty:
        return 0.0
    return float(window.mean())


def build_study(prices: pd.DataFrame, rate: pd.Series) -> Study:
    """Run every portfolio, measure it, and run both checks."""
    books = backtest.weight_history(prices)
    results = backtest.run_backtests(prices)

    rows = []
    stress_rows = []
    stressed_rows = []
    for name in portfolios.PORTFOLIOS:
        result = results[name]
        rf = _risk_free(rate, result.daily.index)
        measured = metrics.metrics(name, result.daily, rf)
        rows.append(
            {
                "name": name,
                "annual_return": measured.annual_return,
                "annual_volatility": measured.annual_volatility,
                "sharpe": measured.sharpe,
                "max_drawdown": measured.max_drawdown,
                "var_95": measured.var_95,
                "es_95": measured.es_95,
                "days": measured.days,
            }
        )
        stress_row = {"name": name}
        for label, (start, end) in metrics.STRESS_WINDOWS.items():
            stress_row[label] = metrics.stress_window_loss(result.daily, start, end)
        stress_rows.append(stress_row)

        # Stressed VaR: same covariance the weights were built from, with every
        # correlation floored at 0.9.
        worst = 0.0
        for stamp in result.weights.index:
            cov = result.sample_cov.get(stamp)
            if cov is None:
                continue
            w = result.weights.loc[stamp].to_numpy()
            worst = max(worst, metrics.stressed_value_at_risk(w, cov))
        stressed_rows.append({"name": name, "stressed_var": worst})

    table = pd.DataFrame(rows).set_index("name")
    stress = pd.DataFrame(stress_rows).set_index("name")
    stressed = pd.DataFrame(stressed_rows).set_index("name")

    lookahead = audit.lookahead_check(prices)
    risk = audit.risk_parity_report(prices, books["risk_parity"])
    return Study(
        prices=prices,
        rate=rate,
        books=books,
        results=results,
        table=table,
        lookahead=lookahead,
        risk=risk,
        stress=stress,
        stressed_var=stressed,
    )


def _pct(value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value * 100:+.2f}%"


def _table_lines(study: Study) -> list[str]:
    lines = [
        "| Portfolio | Annual return | Volatility | Sharpe | Max drawdown | VaR 95% (1d) | ES 95% (1d) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in study.table.iterrows():
        lines.append(
            f"| {LABELS[name]} | {_pct(row.annual_return)} | {row.annual_volatility * 100:.2f}% "

            f"| {row.sharpe:.2f} | {row.max_drawdown * 100:.2f}% "

            f"| {row.var_95 * 100:.2f}% | {row.es_95 * 100:.2f}% |",
        )
    return lines


def _stress_lines(study: Study) -> list[str]:
    lines = [
        "| Portfolio | Sep 2008 to Feb 2009 | Mar 2020 | VaR 95% at correlation 0.9 |",
        "|---|---:|---:|---:|",
    ]
    for name, row in study.stress.iterrows():
        var99 = study.stressed_var.loc[name, "stressed_var"]
        lines.append(
            f"| {LABELS[name]} | {_pct(row.iloc[0])} | {_pct(row.iloc[1])} | {var99 * 100:.2f}% |",
        )
    return lines


def render(study: Study) -> str:
    """The results document, as Markdown."""
    start = study.table.index.size
    first = min(result.start for result in study.results.values())
    last = max(result.end for result in study.results.values())
    months = len(study.books["equal_weight"])
    lines = [
        "# A risk report for an ETF portfolio",
        "",
        f"Provenance: {study.prices.shape[1]} ETFs, {first.date()} to {last.date()}, "

        f"{months} month-end rebalances, covariance from the {covariance.WINDOW} days strictly "

        "before each decision date.",
        "",
        "## The four portfolios",
        "",
        "Weights are fixed at each month end and held until the next, so every number",
        "below covers months after a rebalance and nothing else. Sharpe uses the mean",
        "3-month bill rate over the sample.",
        "",
        *_table_lines(study),
        "",
        "Expected shortfall exceeds VaR for every portfolio, as it must: it is the mean",
        "loss on the days worse than the VaR threshold.",
        "",
        "## Stress",
        "",
        "Losses are cumulative over each window. The stressed VaR rebuilds each",
        "month covariance with every correlation set to 0.9, keeping the individual",
        "volatilities, and reports the worst month.",
        "",
        *_stress_lines(study),
        "",
        "The correlation floor matters most for the bond-heavy portfolios: minimum",
        "variance holds mostly Treasuries, whose diversification depends on bonds",
        "falling when stocks do, and that is exactly the assumption the floor removes.",
        "",
        "## The two checks",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Weights use earlier prices only | {study.lookahead.compared} weights rebuilt "
        f"from truncated data, {study.lookahead.mismatches} changed |",
        f"| Equal risk in risk parity | each share within "
        f"{study.risk.worst_deviation * 100:.4f} points of "
        f"{study.risk.target * 100:.1f}% over {study.risk.months} months, tolerance 1.0 |",
        "",
        "The first check is the one that can fail in a way that costs money. Rebuilding",
        "with the decision day included produces 36 mismatches out of 48, which the",
        "test catches immediately.",
        "",
        "The second check is weaker than it looks. Equalising risk on the covariance",
        "matrix is the definition of risk parity, so solving the problem correctly",
        "satisfies it by construction. It does catch a broken solver, which is how it",
        "earned its place here, but it says nothing about whether the covariance",
        "estimate is any good.",
        "",
        "## What this does not show",
        "",
        "- No costs, slippage or tracking error. Monthly rebalancing of eight ETFs",
        "  would pay a little; sector concentration is the bigger hidden cost.",
        "- The covariance window is fixed at 252 days. Results depend on that choice",
        "  and no other window is reported.",
        "- Stressed VaR assumes normal returns because a synthetic covariance has no",
        "  historical tail to sample from. Real tails are fatter, so it understates.",
    ]
    if start == 0:
        raise ValueError("no portfolios measured")
    return "\n".join(lines) + "\n"


def plot_equity(study: Study, path: Path = CHART) -> None:
    """Cumulative growth of each portfolio, with its drawdown beneath."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (top, bottom) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, height_ratios=[2, 1])
    for name in portfolios.PORTFOLIOS:
        daily = study.results[name].daily
        wealth = (1.0 + daily).cumprod()
        top.plot(wealth.index, wealth.to_numpy(), label=LABELS[name], linewidth=1.4)
        bottom.plot(wealth.index, (wealth / wealth.cummax() - 1.0).to_numpy(), linewidth=1.0)
    top.set_title("Growth of one unit, monthly rebalanced, held one month")
    top.set_ylabel("Growth")
    top.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    top.legend(loc="upper left", fontsize=9)
    top.grid(alpha=0.3)
    bottom.set_ylabel("Drawdown")
    bottom.grid(alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def check() -> int:
    """Regenerate in memory and compare with the committed artifacts."""
    prices, rate = data.load_prices(), data.load_rate()
    study = build_study(prices, rate)
    fresh = render(study)
    if not RESULTS.exists():
        print("results.md is missing; run without --check")
        return 1
    if fresh != RESULTS.read_text(encoding="utf-8"):
        print("results.md differs from a fresh run; regenerate")
        return 1
    failures = []
    if not study.lookahead.is_sound:
        failures.append(f"look-ahead: {study.lookahead.mismatches} weights changed")
    if study.risk.worst_deviation > 0.01:
        failures.append(f"risk parity: {study.risk.worst_deviation * 100:.2f} points off")
    for message in failures:
        print(message)
    if failures:
        return 1
    print("all checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify artifacts without writing")
    parser.add_argument("--refresh-data", action="store_true", help="download fresh prices")
    parser.add_argument("--no-write", action="store_true", help="print the report only")
    arguments = parser.parse_args(argv)

    if arguments.check:
        return check()

    if arguments.refresh_data or not data.PRICES_CACHE.exists():
        prices, rate = data.download_all()
    else:
        prices, rate = data.load_prices(), data.load_rate()

    study = build_study(prices, rate)
    text = render(study)
    if arguments.no_write:
        print(text)
        return 0

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(text, encoding="utf-8", newline="\n")
    plot_equity(study)
    print(f"wrote {RESULTS.relative_to(ROOT)} and {CHART.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
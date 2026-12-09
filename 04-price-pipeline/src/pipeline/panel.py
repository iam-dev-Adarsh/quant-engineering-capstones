"""Build the wide price panel from the pinned raw table.

The two markets keep different holidays, so the joined calendar has dates on
which only one side traded. Forward-filling those is correct for prices but
poisonous for returns: a stale cell repeated across a gap turns a multi-day
move into a one-day move attributed to the wrong day, which is exactly the
kind of error this project exists to prevent. Returns are therefore computed
per ticker on that ticker own trading days, before any alignment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import FX_RATE

__all__ = [
    "MAX_FILL_DAYS",
    "GapReport",
    "Panel",
    "build_panel",
]

MAX_FILL_DAYS = 3


class PanelError(RuntimeError):
    """Raised when the panel cannot be built without hiding a data problem."""


@dataclass(frozen=True, slots=True)
class GapReport:
    """What the forward-fill touched, per ticker.

    filled is the number of cells the fill wrote, max_gap the longest run of
    missing days anywhere in the series, and unfilled how many are still
    missing after the fill.
    """

    filled: pd.Series
    max_gap: pd.Series
    unfilled: pd.Series

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"filled": self.filled, "max_gap": self.max_gap, "unfilled": self.unfilled}
        )


@dataclass(frozen=True, slots=True)
class Panel:
    """The wide panel plus the provenance needed to audit it."""

    prices: pd.DataFrame
    returns: pd.DataFrame
    fx: pd.Series
    gaps: GapReport
    currencies: pd.Series
    long: pd.DataFrame = field(repr=False)

    def trading_days(self) -> pd.Series:
        """Per-ticker count of observed (not filled) observations."""
        return self.long.groupby("ticker").size()


def _longest_gap(series: pd.Series) -> int:
    """Longest run of consecutive missing values."""
    missing = series.isna().to_numpy()
    longest = current = 0
    for flag in missing:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return int(longest)


def _to_usd(long: pd.DataFrame, fx: pd.Series) -> pd.Series:
    """Convert a long table close to USD.

    LSE quotes arrive in pence (GBp) and FRED DEXUSUK is USD per pound, so
    pence must be divided by 100 before the rate is applied.
    """
    prices = long["close"].astype("float64")
    currency = long["currency"]
    rate = long["date"].map(fx)
    converted = prices
    converted = converted.where(~currency.eq("GBP"), prices * rate)
    converted = converted.where(~currency.eq("GBp"), prices / 100.0 * rate)
    return converted


def build_panel(
    prices: pd.DataFrame,
    fx_frame: pd.DataFrame,
    *,
    max_fill_days: int = MAX_FILL_DAYS,
) -> Panel:
    """Join both calendars, convert to USD, and forward-fill short gaps."""
    long = prices.copy()
    long["date"] = pd.to_datetime(long["date"])
    for column in ("close", "currency"):
        if column not in long:
            raise PanelError(f"raw prices are missing the {column!r} column")

    fx = (
        fx_frame.assign(date=pd.to_datetime(fx_frame["date"]))
        .drop_duplicates(subset="date", keep="last")
        .set_index("date")["rate"]
        .sort_index()
        .astype("float64")
        .rename(FX_RATE)
    )
    if fx.empty:
        raise PanelError("the FX series is empty")

    closes = long.dropna(subset=["close"])
    currencies = closes.groupby("ticker")["currency"].first()
    needs_fx = currencies.isin(["GBp", "GBP"])
    if bool(needs_fx.any()) and fx.empty:
        raise PanelError("pence-quoted tickers need an FX series")

    long["usd_close"] = _to_usd(long, fx)
    long = long.dropna(subset=["usd_close"])

    if long.duplicated(subset=["date", "ticker"]).any():
        raise PanelError("duplicate (date, ticker) rows before pivoting")

    wide = long.pivot(index="date", columns="ticker", values="usd_close").sort_index()
    local = long.pivot(index="date", columns="ticker", values="close").sort_index()

    missing_before = wide.isna().sum()
    filled_wide = wide.ffill(limit=max_fill_days)
    missing_after = filled_wide.isna().sum()
    max_gap = pd.Series(
        {ticker: _longest_gap(wide[ticker]) for ticker in wide.columns}, dtype="int64"
    )
    report = GapReport(
        filled=(missing_before - missing_after).astype("int64"),
        max_gap=max_gap,
        unfilled=missing_after.astype("int64"),
    )

    # Returns come from each ticker own trading days, never from a filled cell.
    returns = local.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    return Panel(
        prices=filled_wide,
        returns=returns.reindex(filled_wide.index),
        fx=fx,
        gaps=report,
        currencies=currencies,
        long=long,
    )


def fx_on(panel: Panel, dates: pd.Index) -> pd.Series:
    """The FX rate carried forward onto arbitrary market dates."""
    return panel.fx.reindex(dates).ffill()

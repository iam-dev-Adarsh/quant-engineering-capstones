"""Download SPY daily closes and turn them into log returns.

The series is pinned to a parquet cache after one download. Yahoo revises its
adjusted history between fetches, which would otherwise make every published
forecast drift between runs.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "PRICE_CACHE",
    "PriceSeries",
    "TICKER",
    "cache_digest",
    "cached_prices",
    "fetch_prices",
    "load_series",
    "write_cache",
]

TICKER = "SPY"
ROOT = Path(__file__).resolve().parents[2]
PRICE_CACHE = ROOT / "data" / "spy.parquet"

# 2008-01-01 through the end of 2026, which is well past the 15 years required.
DEFAULT_START = int(datetime(2008, 1, 1, tzinfo=UTC).timestamp())
DEFAULT_END = int(datetime(2027, 1, 1, tzinfo=UTC).timestamp())

CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={start}&period2={end}&interval=1d&events=div,split"
)
USER_AGENT = "Mozilla/5.0"


class DataError(RuntimeError):
    """Raised when the price source returns something unusable."""


@dataclass(frozen=True, slots=True)
class PriceSeries:
    """Adjusted closes and the log returns derived from them."""

    prices: pd.Series
    returns: pd.Series

    def __post_init__(self) -> None:
        if not self.prices.index.is_monotonic_increasing:
            raise DataError("price index is not increasing")
        if self.prices.index.has_duplicates:
            raise DataError("price index contains duplicate dates")
        if not np.isfinite(self.prices.to_numpy()).all():
            raise DataError("prices contain non-finite values")
        # The first return is undefined, not zero. Dropping it silently would
        # shift every later window by one day and contaminate every forecast.
        if self.returns.isna().any():
            raise DataError("returns contain NaN; the first return must be dropped")
        if len(self.returns) != len(self.prices) - 1:
            raise DataError("returns length does not match prices minus one")

    @property
    def years(self) -> float:
        span = self.prices.index[-1] - self.prices.index[0]
        return span.days / 365.25


def _extract_chart(payload: dict, ticker: str) -> pd.Series:
    """Pull adjusted closes out of a Yahoo chart response."""
    try:
        result = payload["chart"]["result"][0]
    except (KeyError, IndexError, TypeError) as error:
        raise DataError(f"unexpected chart payload for {ticker}") from error

    timestamps = result.get("timestamp")
    if not timestamps:
        raise DataError(f"no timestamps returned for {ticker}")

    adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    index = pd.DatetimeIndex(
        [datetime.fromtimestamp(ts, UTC).date() for ts in timestamps], name="date"
    )
    series = pd.Series(adjusted, index=index, name=ticker, dtype="float64")

    # Yahoo repeats the current day while the market is open; keep the last
    # observation per date so the index stays unique.
    series = series[~series.index.duplicated(keep="last")]
    series = series.dropna()
    return series.sort_index()


def fetch_prices(
    ticker: str = TICKER,
    start: int = DEFAULT_START,
    end: int = DEFAULT_END,
) -> pd.Series:
    """Download daily adjusted closes from Yahoo Finance."""
    url = CHART_URL.format(ticker=ticker, start=start, end=end)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except OSError as error:
        raise DataError(f"could not reach the price source: {error}") from error

    series = _extract_chart(payload, ticker)
    if len(series) < 2_500:
        raise DataError(f"only {len(series)} rows returned for {ticker}; expected 15+ years")
    return series


def cache_digest(prices: pd.Series) -> str:
    """Stable hash of a price series, used to pin the sample."""
    import hashlib

    payload = np.ascontiguousarray(prices.to_numpy(dtype="float64"))
    digest = hashlib.sha256()
    digest.update(str(prices.index[0]).encode())
    digest.update(str(prices.index[-1]).encode())
    digest.update(payload.tobytes())
    return digest.hexdigest()


def write_cache(prices: pd.Series, path: Path = PRICE_CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_frame().to_parquet(path)


def cached_prices(path: Path = PRICE_CACHE) -> pd.Series | None:
    """Read the pinned series, or None when it has not been created."""
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    series = frame.iloc[:, 0]
    series.name = frame.columns[0]
    return series


def log_returns(prices: pd.Series) -> pd.Series:
    """Continuous returns, with the undefined first day dropped rather than filled."""
    values = np.log(prices.astype("float64"))
    returns = values.diff().dropna()
    returns.name = "log_return"
    return returns


def load_series(
    prices: pd.Series | None = None,
    use_cache: bool = True,
    path: Path = PRICE_CACHE,
) -> PriceSeries:
    """Resolve the price series and derive returns.

    An explicit `prices` argument always wins, then the pinned cache, then a
    download. One code path means a refresh is a decision, not a side effect.
    """
    if prices is None and use_cache:
        prices = cached_prices(path)
    if prices is None:
        prices = fetch_prices()
    if prices.isna().any():
        raise DataError("prices contain NaN")
    return PriceSeries(prices=prices, returns=log_returns(prices))

"""Download raw daily price files and the pound-dollar rate.

Every series is pinned to parquet after one download so the published numbers
reproduce exactly; Yahoo revises adjusted history between fetches.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import pandas as pd

__all__ = [
    "FX_RATE",
    "LSE_TICKERS",
    "TICKERS",
    "US_TICKERS",
    "download_all",
    "fetch_fx",
    "fetch_prices",
    "load_raw",
    "write_raw",
]

ROOT = Path(__file__).resolve().parents[2]
RAW_CACHE = ROOT / "data" / "prices.parquet"
SPLITS_CACHE = ROOT / "data" / "splits.parquet"
FX_CACHE = ROOT / "data" / "fx.parquet"

US_TICKERS = (
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "XOM", "JNJ", "WMT",
    "PG", "KO", "CSCO", "IBM", "MCD", "MMM", "CAT", "BA", "VZ", "PFE",
)
LSE_TICKERS = ("BP.L", "HSBA.L")
TICKERS = US_TICKERS + LSE_TICKERS

FX_RATE = "DEXUSUK"

CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={start}&period2={end}&interval=1d&events=div,split"
)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

START_YEAR = 2015
END_YEAR = 2027


class DataError(RuntimeError):
    """Raised when a source returns something unusable."""


def _get(url: str, timeout: int = 60) -> bytes:
    # FRED closes the connection when a browser User-Agent arrives without an
    # Accept header, so both are sent on every request. Yahoo ignores them.
    headers = {"User-Agent": USER_AGENT, "Accept": "text/csv,*/*"}
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except OSError as error:
        raise DataError(f"could not reach {url.split('?')[0]}: {error}") from error


@dataclass(frozen=True, slots=True)
class ChartResult:
    """Unadjusted closes and split events for one ticker."""

    prices: pd.DataFrame
    splits: pd.DataFrame


def fetch_prices(ticker: str, start_year: int = START_YEAR, end_year: int = END_YEAR) -> ChartResult:
    """Download unadjusted closes plus split events from Yahoo Finance.

    Unadjusted closes are kept deliberately: a split shows up there as a large
    move, which is what the audit step has to find and explain. Adjusted closes
    are fetched as well so the audit can confirm it removed them.
    """
    start = int(datetime(start_year, 1, 1, tzinfo=UTC).timestamp())
    end = int(datetime(end_year, 1, 1, tzinfo=UTC).timestamp())
    payload = json.loads(_get(CHART_URL.format(ticker=ticker, start=start, end=end)))

    try:
        result = payload["chart"]["result"][0]
    except (KeyError, IndexError, TypeError) as error:
        raise DataError(f"unexpected chart payload for {ticker}") from error

    timestamps = result.get("timestamp") or []
    if not timestamps:
        raise DataError(f"no prices returned for {ticker}")

    indicators = result["indicators"]
    raw_close = indicators["quote"][0]["close"]
    adjusted = indicators.get("adjclose", [{}])[0].get("adjclose", raw_close)
    dates = pd.DatetimeIndex(
        [datetime.fromtimestamp(ts, UTC).date() for ts in timestamps], name="date"
    )
    prices = pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "close": pd.Series(raw_close, dtype="float64").to_numpy(),
            "adj_close": pd.Series(adjusted, dtype="float64").to_numpy(),
            "currency": result["meta"].get("currency", "UNKNOWN"),
        }
    )
    prices = prices.dropna(subset=["close", "adj_close"])
    prices = prices.drop_duplicates(subset=["date"], keep="last")

    events = (result.get("events") or {}).get("splits") or {}
    rows = [
        {
            "date": datetime.fromtimestamp(int(event["date"]), UTC).date(),
            "ticker": ticker,
            "numerator": float(event.get("numerator", 0.0)),
            "denominator": float(event.get("denominator", 0.0)),
        }
        for event in events.values()
    ]
    splits = pd.DataFrame(rows, columns=["date", "ticker", "numerator", "denominator"])
    splits["date"] = pd.to_datetime(splits["date"])
    return ChartResult(prices=prices, splits=splits)


def fetch_fx(series: str = FX_RATE) -> pd.DataFrame:
    """Download the daily USD-per-GBP rate from FRED.

    FRED writes an empty cell on holidays, which pandas reads as NaN. Those rows
    are dropped rather than filled, because filling is a pipeline decision that
    belongs in one visible place.
    """
    url = FRED_URL.format(series=series, start=f"{START_YEAR}-01-01", end=f"{END_YEAR}-01-01")
    text = _get(url).decode("utf-8", "replace")
    frame = pd.read_csv(StringIO(text))
    frame.columns = ["date", "rate"]
    frame["date"] = pd.to_datetime(frame["date"])
    frame["rate"] = pd.to_numeric(frame["rate"], errors="coerce")
    frame = frame.dropna(subset=["rate"]).sort_values("date").reset_index(drop=True)
    if frame.empty:
        raise DataError(f"no observations returned for {series}")
    return frame


def write_raw(prices: pd.DataFrame, splits: pd.DataFrame, fx: pd.DataFrame) -> None:
    RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(RAW_CACHE, index=False)
    splits.to_parquet(SPLITS_CACHE, index=False)
    fx.to_parquet(FX_CACHE, index=False)


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the pinned caches without touching the network."""
    missing = [
        path.name
        for path in (RAW_CACHE, SPLITS_CACHE, FX_CACHE)
        if not path.exists()
    ]
    if missing:
        raise DataError(f"missing caches {missing}; run with --refresh-data first")
    return (
        pd.read_parquet(RAW_CACHE),
        pd.read_parquet(SPLITS_CACHE),
        pd.read_parquet(FX_CACHE),
    )


def download_all(tickers: tuple[str, ...] = TICKERS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch every series and pin the result."""
    price_frames: list[pd.DataFrame] = []
    split_frames: list[pd.DataFrame] = []
    for ticker in tickers:
        result = fetch_prices(ticker)
        price_frames.append(result.prices)
        if not result.splits.empty:
            split_frames.append(result.splits)
    prices = pd.concat(price_frames, ignore_index=True)
    splits = (
        pd.concat(split_frames, ignore_index=True)
        if split_frames
        else pd.DataFrame(columns=["date", "ticker", "numerator", "denominator"])
    )
    fx = fetch_fx()
    write_raw(prices, splits, fx)
    return prices, splits, fx

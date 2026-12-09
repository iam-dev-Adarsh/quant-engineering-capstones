"""Download adjusted closes for eight ETFs and the 3-month bill rate."""

from __future__ import annotations

import json
import urllib.request
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import pandas as pd

__all__ = [
    "CASH_RATE",
    "DATA_START",
    "TICKERS",
    "DataError",
    "download_all",
    "load_prices",
    "load_rate",
]

ROOT = Path(__file__).resolve().parents[2]
PRICES_CACHE = ROOT / "data" / "prices.parquet"
RATE_CACHE = ROOT / "data" / "dtb3.parquet"

TICKERS = ("SPY", "EFA", "EEM", "IEF", "TLT", "LQD", "GLD", "VNQ")
CASH_RATE = "DTB3"
DATA_START = "2005-12-01"
DATA_END = "2026-12-31"

CHART_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={start}&period2={end}&interval=1d&events=div,split"
)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
HEADERS = {"User-Agent": USER_AGENT, "Accept": "text/csv,*/*"}


class DataError(RuntimeError):
    """Raised when a source returns something unusable."""


def _get(url: str, timeout: int = 60) -> bytes:
    try:
        request = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return r.read()
    except OSError as error:
        raise DataError(f"could not reach {url.split(chr(63))[0]}: {error}") from error


def fetch_prices(ticker: str) -> pd.Series:
    """Adjusted closes for one ticker, indexed by date."""
    start = int(datetime.fromisoformat(DATA_START).replace(tzinfo=UTC).timestamp())
    end = int(datetime.fromisoformat(DATA_END).replace(tzinfo=UTC).timestamp())
    url = CHART_URL.format(ticker=ticker, start=start, end=end)
    payload = json.loads(_get(url))
    try:
        result = payload["chart"]["result"][0]
    except (KeyError, IndexError, TypeError) as error:
        raise DataError(f"unexpected chart payload for {ticker}") from error
    stamps = result.get("timestamp") or []
    if not stamps:
        raise DataError(f"no prices for {ticker}")
    adjusted = result["indicators"]["adjclose"][0]["adjclose"]
    index = pd.DatetimeIndex([datetime.fromtimestamp(t, UTC).date() for t in stamps], name="date")
    series = pd.Series(adjusted, index=index, name=ticker, dtype="float64").dropna()
    return series[~series.index.duplicated(keep="last")].sort_index()


def fetch_rate(series: str = CASH_RATE) -> pd.Series:
    """The 3-month bill rate, in percent, indexed by date.

    FRED writes blanks on holidays; those are dropped here and carried forward
    only when a value is actually needed, so the fill stays visible.
    """
    url = FRED_URL.format(series=series, start=DATA_START, end=DATA_END)
    frame = pd.read_csv(StringIO(_get(url).decode("utf-8", "replace")))
    frame.columns = ["date", "rate"]
    frame["date"] = pd.to_datetime(frame["date"])
    frame["rate"] = pd.to_numeric(frame["rate"], errors="coerce")
    frame = frame.dropna(subset=["rate"]).sort_values("date")
    if frame.empty:
        raise DataError(f"no observations for {series}")
    return frame.set_index("date")["rate"].astype("float64").rename(series)


def download_all() -> tuple[pd.DataFrame, pd.Series]:
    """Fetch every series and pin it."""
    frames = {ticker: fetch_prices(ticker) for ticker in TICKERS}
    prices = pd.DataFrame(frames).sort_index()
    rate = fetch_rate()
    PRICES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(PRICES_CACHE)
    rate.to_frame().to_parquet(RATE_CACHE)
    return prices, rate


def load_prices() -> pd.DataFrame:
    if not PRICES_CACHE.exists():
        raise DataError("missing price cache; run with --refresh-data first")
    return pd.read_parquet(PRICES_CACHE)


def load_rate() -> pd.Series:
    if not RATE_CACHE.exists():
        raise DataError("missing rate cache; run with --refresh-data first")
    return pd.read_parquet(RATE_CACHE).iloc[:, 0]
"""Data acquisition and cleaning for the market beta study.

Two sources feed the study: Kenneth French's published factor files and
monthly adjusted closes from Yahoo Finance. Both are hostile in their own way,
and this module is where every one of those problems is handled once.

Factors
    French ships each file as a ZIP holding a latin-1 CSV with several
    free-text header lines, a monthly block, a blank line, and then annual
    tables. A naive read_csv call either crashes or silently ingests the
    annual rows as if they were months.

    Values are quoted in percent, not decimal. Compared with stock returns,
    which are decimal, every factor is a hundredth of its true size and every
    fitted slope is inflated a hundredfold.

Prices
    Yahoo's adjclose is already back-adjusted for splits and dividends, so it
    must be used alone. Mixing it with the raw close series produces returns
    that look plausible and are wrong.

    The API repeats the final month at the boundary timestamp, so two rows can
    carry the same month and the series must be de-duplicated keeping the last
    observation. Months are keyed to month end so a price series and a factor
    series can be joined without a silent off-by-one.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Final

import pandas as pd

__all__ = [
    "FACTOR_COLUMNS",
    "FRENCH_FACTORS_URL",
    "TICKERS",
    "DataError",
    "Dataset",
    "PricePanel",
    "PRICE_CACHE",
    "cache_digest",
    "cached_prices",
    "fetch_french_factors",
    "fetch_prices",
    "load_dataset",
    "parse_french_factors",
    "write_cache",
]

FRENCH_FACTORS_URL: Final = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_CSV.zip"
)

TICKERS: Final[tuple[str, ...]] = (
    "AAPL",
    "MSFT",
    "CSCO",
    "KO",
    "MCD",
    "MMM",
    "IBM",
    "PG",
    "PEP",
    "WMT",
)

FACTOR_COLUMNS: Final[tuple[str, ...]] = ("Mkt-RF", "SMB", "HML", "RF")

YAHOO_CHART_URL: Final = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={start}&period2={end}&interval=1mo&events=div,split"
)
USER_AGENT: Final = "Mozilla/5.0 (compatible; market-betas-research/1.0)"

# 2006-01-01 and 2030-01-01 as Unix seconds. The end date is deliberately past
# any data Yahoo can hold so the request never truncates the series.
DEFAULT_START: Final = 1_136_073_600
DEFAULT_END: Final = 1_893_456_000


class DataError(RuntimeError):
    """Raised when a downloaded file does not have the expected shape."""


@dataclass(frozen=True, slots=True)
class PricePanel:
    """Monthly adjusted closes, one column per ticker, indexed by month end."""

    prices: pd.DataFrame
    duplicates_removed: tuple[str, ...]


def _download(url: str, timeout: float = 60.0) -> bytes:
    """Fetch a URL and return its raw bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.URLError as exc:
        raise DataError(f"download failed for {url}: {exc}") from exc


def fetch_french_factors(url: str = FRENCH_FACTORS_URL) -> str:
    """Download the three-factor ZIP and return the CSV text inside it.

    Decoded as latin-1 because the file contains dashes and accents that are
    not valid UTF-8. Decoding as UTF-8 raises on the first header line.
    """
    payload = _download(url)
    try:
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise DataError(f"expected one CSV in the ZIP, found {members}")
            raw = archive.read(members[0])
    except zipfile.BadZipFile as exc:
        raise DataError("factor download is not a valid ZIP archive") from exc
    return raw.decode("latin-1")


def parse_french_factors(
    text: str,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Parse the monthly block of a French factor file into decimal returns.

    The monthly block is found structurally rather than at a fixed line
    number: it begins at the first row whose leading field is a six-digit
    year-month and ends at the first row that is neither another monthly row
    nor a four-digit annual year label. Annual tables are discarded instead of
    being averaged into the months.

    Returns a frame indexed by month end with columns Mkt-RF, SMB, HML and RF
    as decimals, so a value of 2.89 in the file becomes 0.0289.
    """
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        fields = [field.strip() for field in stripped.split(",")]
        head = fields[0]
        monthly_row = len(head) == 6 and head.isdigit()
        annual_label = len(head) == 4 and head.isdigit()
        if monthly_row:
            rows.append(fields)
        elif rows and not annual_label:
            break

    if not rows:
        raise DataError("no monthly rows found in the factor file")

    expected = 1 + len(FACTOR_COLUMNS)
    widths = {len(row) for row in rows}
    if widths != {expected}:
        raise DataError(f"expected {expected} fields per factor row, saw {sorted(widths)}")

    index = pd.to_datetime([row[0] for row in rows], format="%Y%m") + pd.offsets.MonthEnd(0)
    values = [[float(cell) for cell in row[1:]] for row in rows]
    frame = pd.DataFrame(values, index=index, columns=list(FACTOR_COLUMNS))

    if frame.index.has_duplicates:
        raise DataError("factor file contains duplicate months")

    # Percent to decimal. This is the most consequential line in the module:
    # without it every beta is off by a factor of one hundred.
    decimals = frame / 100.0

    if start is not None:
        decimals = decimals.loc[decimals.index >= pd.Timestamp(start)]
    if end is not None:
        decimals = decimals.loc[decimals.index <= pd.Timestamp(end)]
    return decimals


def _fetch_one_chart(
    ticker: str,
    start: int,
    end: int,
    timeout: float,
) -> tuple[pd.Series, bool]:
    """Return one ticker's monthly adjusted closes and whether rows collapsed."""
    url = YAHOO_CHART_URL.format(ticker=ticker, start=start, end=end)
    payload = json.loads(_download(url, timeout=timeout))

    chart = payload.get("chart", {})
    failure = chart.get("error")
    if failure:
        raise DataError(f"{ticker}: {failure}")

    results = chart.get("result") or []
    if not results:
        raise DataError(f"{ticker}: empty chart response")

    result = results[0]
    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators", {})
    adjusted = indicators.get("adjclose")
    if not adjusted:
        raise DataError(f"{ticker}: response has no adjclose block")

    closes = adjusted[0].get("adjclose") or []
    if len(closes) != len(timestamps):
        raise DataError(f"{ticker}: {len(closes)} closes for {len(timestamps)} timestamps")

    stamps = pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None)
    series = pd.Series(closes, index=stamps, dtype="float64", name=ticker)
    series = series.dropna()
    if series.empty:
        raise DataError(f"{ticker}: no usable closes")

    # Month-end labels. The API repeats the final month at the boundary
    # timestamp, so resampling collapses those rows; keep the last observation.
    monthly = series.resample("ME").last().dropna()
    collapsed = len(monthly) < len(series)
    if monthly.index.has_duplicates:
        monthly = monthly[~monthly.index.duplicated(keep="last")]
    return monthly, collapsed


def fetch_prices(
    tickers: tuple[str, ...] = TICKERS,
    start: int = DEFAULT_START,
    end: int = DEFAULT_END,
    timeout: float = 60.0,
) -> PricePanel:
    """Download monthly adjusted closes for every ticker.

    Each ticker keeps its own history; callers align them. A missing month
    inside a ticker's own history is a data defect rather than a market
    closure, so it raises instead of being forward-filled. Filling a price
    hides a real move and biases the residual variance behind every standard
    error in the study.
    """
    collected: dict[str, pd.Series] = {}
    collapsed: list[str] = []
    for ticker in tickers:
        series, collapsed_here = _fetch_one_chart(ticker, start, end, timeout)
        collected[ticker] = series
        if collapsed_here:
            collapsed.append(ticker)

    prices = pd.DataFrame(collected).sort_index()
    for ticker in tickers:
        column = prices[ticker].dropna()
        if column.empty:
            raise DataError(f"{ticker}: no data returned")
        expected = pd.date_range(column.index.min(), column.index.max(), freq="ME")
        missing = expected.difference(column.index)
        if len(missing):
            sample = ", ".join(day.strftime("%Y-%m") for day in missing[:6])
            raise DataError(f"{ticker}: missing months inside its history: {sample}")
    return PricePanel(prices=prices, duplicates_removed=tuple(collapsed))


PRICE_CACHE: Final = Path(__file__).resolve().parents[2] / "data" / "prices.parquet"


def cache_digest(frame: pd.DataFrame) -> str:
    """Hash a frame's index, columns, and values to pin the cached panel.

    Values are hashed as raw float64 bytes rather than as formatted text, so a
    difference in the last bit counts and the pin stays honest.
    """
    digest = hashlib.sha256()
    digest.update(frame.index.to_numpy(dtype="datetime64[ns]").tobytes())
    digest.update(frame.columns.to_numpy(dtype=str).tobytes())
    digest.update(frame.to_numpy(dtype="float64").tobytes())
    return digest.hexdigest()


def cached_prices(path: Path = PRICE_CACHE) -> PricePanel | None:
    """Load the pinned price panel, or return None when no cache exists."""
    if not path.exists():
        return None
    prices = pd.read_parquet(path)
    if prices.empty or not prices.index.is_monotonic_increasing:
        raise DataError(f"price cache {path} is malformed")
    return PricePanel(prices=prices, duplicates_removed=())


def write_cache(prices: pd.DataFrame, path: Path = PRICE_CACHE) -> None:
    """Persist a downloaded price panel so later runs reproduce its numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(path)


@dataclass(frozen=True, slots=True)
class Dataset:
    """Monthly returns and factors aligned on the months they share.

    Returns rather than prices, because every downstream calculation works in
    returns and a price frame invites callers to difference it a second time,
    which silently drops a month and shifts the whole alignment.
    """

    factors: pd.DataFrame
    returns: pd.DataFrame

    @property
    def months(self) -> pd.DatetimeIndex:
        return self.returns.index

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(self.returns.columns)

    @property
    def excess_returns(self) -> pd.DataFrame:
        """Stock returns minus the risk-free rate, one column per ticker."""
        return self.returns.sub(self.factors["RF"], axis=0)


def load_dataset(
    factor_text: str | None = None,
    tickers: tuple[str, ...] = TICKERS,
    panel: PricePanel | None = None,
    use_cache: bool = True,
) -> Dataset:
    """Load factors and prices and restrict them to the months both cover.

    The intersection matters because a monthly return needs a previous price,
    so the first month of the price history can never produce one. Trimming to
    shared months after differencing keeps the return series and the factor
    table the same length, which every later step assumes.
    """
    text = factor_text if factor_text is not None else fetch_french_factors()
    factors = parse_french_factors(text)

    pinned = cached_prices() if panel is None and use_cache else None
    if panel is not None:
        prices_panel = panel
    elif pinned is not None:
        prices_panel = pinned
    else:
        prices_panel = fetch_prices(tickers)
    usable = prices_panel.prices.loc[prices_panel.prices.notna().all(axis=1)]

    returns = usable.pct_change(fill_method=None).iloc[1:]

    if returns.isna().to_numpy().any():
        bad = returns.columns[returns.isna().any()].tolist()
        raise DataError(f"missing returns for {bad} after alignment")

    common = returns.index.intersection(factors.index)
    if len(common) < 60:
        raise DataError(f"only {len(common)} shared months between prices and factors")

    return Dataset(
        factors=factors.loc[common].astype("float64"),
        returns=returns.loc[common].astype("float64"),
    )

"""Price download, cache and CSV fallback."""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from mcrisk.config import Settings
from mcrisk.data.cleaning import drop_unfinished_day

logger = logging.getLogger(__name__)


class DataError(RuntimeError):
    """Raised when real price data is unavailable or unusable."""


def cache_path(settings: Settings) -> Path:
    """Cache file for this ticker set and date range."""
    data = settings.data
    key = "|".join([*sorted(settings.portfolio.tickers), str(data.start), str(data.end)])
    digest = hashlib.sha256(key.encode()).hexdigest()[:10]
    return settings.path(data.cache_dir) / f"prices_{digest}.parquet"


def load_prices(settings: Settings, refresh: bool = False) -> pd.DataFrame:
    """Return raw adjusted closes from cache, Yahoo Finance or the CSV fallback."""
    cache = cache_path(settings)
    if cache.is_file() and not refresh:
        logger.info("Using cached prices: %s", cache.name)
        return pd.read_parquet(cache)
    try:
        prices = _download(settings)
    except DataError as error:
        prices = _fallback(settings, error)
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache)
    return prices


def _download(settings: Settings) -> pd.DataFrame:
    """Fetch dividend-adjusted closes; the end date is inclusive."""
    tickers = settings.portfolio.tickers
    data = settings.data
    end = data.end + dt.timedelta(days=1) if data.end else None
    try:
        frame = yf.download(tickers, start=data.start, end=end, auto_adjust=True, progress=False)
    except Exception as error:  # yfinance raises many unrelated types
        raise DataError(f"Yahoo Finance download failed: {error}") from error
    if frame is None or frame.empty:
        raise DataError("Yahoo Finance returned no data")
    closes = frame["Close"].reindex(columns=tickers)
    now = pd.Timestamp.now(tz=data.timezone)
    return _validate(drop_unfinished_day(closes, now, data.market_close), tickers)


def _fallback(settings: Settings, error: DataError) -> pd.DataFrame:
    """Use the user's CSV if present, otherwise stop."""
    path = settings.path(settings.data.csv_fallback)
    if not path.is_file():
        raise DataError(f"{error}. No CSV fallback at {path}") from error
    logger.warning("%s. Using CSV fallback %s", error, path)
    prices = read_csv(path, settings.portfolio.tickers)
    return prices.loc[str(settings.data.start) : str(settings.data.end or prices.index[-1])]


def read_csv(path: Path, tickers: list[str]) -> pd.DataFrame:
    """Read adjusted closes: a date column followed by one column per ticker."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return _validate(prices.reindex(columns=tickers), tickers)


def _validate(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    empty = [t for t in tickers if prices[t].notna().sum() == 0]
    if empty:
        raise DataError(f"no prices for: {', '.join(empty)}")
    if (prices <= 0).any().any():
        raise DataError("prices must be positive")
    if prices.index.has_duplicates:
        raise DataError("duplicate dates in price data")
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).rename("Date")
    prices.columns.name = None
    return prices.astype(float)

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
from mcrisk.data.quality import market_gaps

logger = logging.getLogger(__name__)

REPAIRED = "repaired_days"  # stored in the DataFrame attributes
HOURLY_HISTORY = pd.Timedelta(days=729)  # Yahoo limit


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
        return pd.read_parquet(cache)[settings.portfolio.tickers]  # order may differ
    try:
        prices = _download(settings)
    except DataError as error:
        prices = _fallback(settings, error)
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(cache)
    return prices


def _download(settings: Settings) -> pd.DataFrame:
    """Fetch dividend-adjusted closes; the configured end date is inclusive."""
    tickers = settings.portfolio.tickers
    data = settings.data
    end = data.end + dt.timedelta(days=1) if data.end else None
    frame = _fetch(tickers, start=data.start, end=end)
    if frame.empty:
        raise DataError("Yahoo Finance returned no data")
    adjusted = frame["Adj Close"].reindex(columns=tickers)
    factors = adjusted / frame["Close"].reindex(columns=tickers)
    now = pd.Timestamp.now(tz=data.timezone)
    prices = _validate(drop_unfinished_day(adjusted, now, data.market_close), tickers)
    return _repair_gaps(prices, factors, data.timezone)


def _fetch(tickers: list[str], **options: object) -> pd.DataFrame:
    """Call yfinance and turn its errors into DataError."""
    try:
        frame = yf.download(tickers, auto_adjust=False, progress=False, **options)
    except Exception as error:  # yfinance raises many unrelated types
        raise DataError(f"Yahoo Finance download failed: {error}") from error
    return pd.DataFrame() if frame is None else frame


def _repair_gaps(prices: pd.DataFrame, factors: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Fill trading days missing from the daily feed with the last hourly price.

    Without this, one return would cover several days and inflate volatility.
    Yahoo keeps hourly prices for about two years, so older gaps stay open.
    """
    repaired = {}
    gaps = market_gaps(prices)
    for day in gaps[gaps > pd.Timestamp.now() - HOURLY_HISTORY]:
        try:
            hourly = _fetch(list(prices), start=day, end=day + pd.Timedelta(days=1), interval="1h")
        except DataError as error:
            logger.warning("%s", error)
            continue
        if hourly.empty:
            continue
        closes = hourly["Close"].reindex(columns=prices.columns).tz_convert(timezone)
        last = closes[closes.index.date == day.date()].ffill()
        if last.empty or last.iloc[-1].isna().any():
            continue
        # The next known dividend factor also applies to the missing day.
        repaired[day] = last.iloc[-1] * factors.bfill().loc[day:].iloc[0]
    if not repaired:
        return prices
    dates = [f"{day:%Y-%m-%d}" for day in repaired]
    logger.warning("Missing daily prices filled from hourly data: %s", ", ".join(dates))
    filled = pd.concat([prices, pd.DataFrame(repaired).T]).sort_index().rename_axis("Date")
    filled.attrs[REPAIRED] = dates
    return filled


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

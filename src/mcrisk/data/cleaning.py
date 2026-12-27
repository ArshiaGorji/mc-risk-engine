"""Price alignment and return calculation."""

from __future__ import annotations

import datetime as dt

import pandas as pd


def drop_unfinished_day(prices: pd.DataFrame, now: pd.Timestamp, close: dt.time) -> pd.DataFrame:
    """Remove today's row while the exchange is still open."""
    if prices.empty or prices.index[-1].date() != now.date() or now.time() >= close:
        return prices
    return prices.iloc[:-1]


def clean_prices(prices: pd.DataFrame, max_fill_days: int, min_traded_share: float) -> pd.DataFrame:
    """Align dates and fill short gaps; rows with longer gaps are dropped."""
    traded = prices.notna().mean(axis=1) >= min_traded_share
    aligned = prices.loc[traded].sort_index()
    return aligned.ffill(limit=max_fill_days).dropna()


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns."""
    return prices.pct_change().iloc[1:]

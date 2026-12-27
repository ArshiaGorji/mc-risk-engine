"""Data quality checks."""

from __future__ import annotations

import pandas as pd
from pandas.tseries.offsets import Day, Easter

FIXED_HOLIDAYS = {(1, 1), (5, 1), (12, 24), (12, 25), (12, 26), (12, 31)}
# Xetra also closed on Whit Monday and 3 October in most years up to 2021.
LAST_YEAR_EXTRA_HOLIDAYS = 2021
LARGEST_MOVES = 3


def xetra_holidays(year: int) -> set[pd.Timestamp]:
    """Xetra closing days of one year."""
    easter = pd.Timestamp(year, 1, 1) + Easter()
    days = {pd.Timestamp(year, m, d) for m, d in FIXED_HOLIDAYS}
    days |= {easter - Day(2), easter + Day(1)}
    if year <= LAST_YEAR_EXTRA_HOLIDAYS:
        days |= {easter + Day(50), pd.Timestamp(year, 10, 3)}
    return days


def expected_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Weekdays on which Xetra should have traded."""
    holidays = set().union(*(xetra_holidays(y) for y in range(start.year, end.year + 1)))
    return pd.bdate_range(start, end).difference(pd.DatetimeIndex(sorted(holidays)))


def market_gaps(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Expected sessions with no price for any asset."""
    observed = prices.dropna(how="all").index
    return expected_sessions(observed[0], observed[-1]).difference(observed)


def longest_gap(series: pd.Series) -> int:
    """Longest run of missing values between two valid prices."""
    inner = series.loc[series.first_valid_index() : series.last_valid_index()].isna()
    runs = inner.groupby((~inner).cumsum()).sum()
    return int(runs.max())


def quality_report(prices: pd.DataFrame, max_fill_days: int) -> pd.DataFrame:
    """Quality summary per ticker, based on the raw prices."""
    rows = []
    for ticker in prices:
        series = prices[ticker]
        valid = series.dropna()
        sessions = expected_sessions(valid.index[0], valid.index[-1])
        returns = valid.pct_change().dropna()
        largest = returns.loc[returns.abs().nlargest(LARGEST_MOVES).index]
        gap = longest_gap(series.reindex(series.index.union(sessions)))
        rows.append(
            {
                "ticker": ticker,
                "first_date": valid.index[0].date(),
                "last_date": valid.index[-1].date(),
                "observations": len(valid),
                "missing_days": len(sessions.difference(valid.index)),
                "longest_gap": gap,
                "long_gap_flag": gap > max_fill_days,
                "zero_return_days": int((returns == 0).sum()),
                "largest_moves": "; ".join(f"{d:%Y-%m-%d} {r:+.1%}" for d, r in largest.items()),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")

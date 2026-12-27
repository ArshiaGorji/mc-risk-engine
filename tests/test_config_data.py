"""Configuration, cleaning and data loading."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mcrisk.config import DEFAULT_CONFIG, Portfolio, RiskSettings, load_settings
from mcrisk.data import loader
from mcrisk.data.cleaning import clean_prices, drop_unfinished_day, simple_returns
from mcrisk.data.quality import expected_sessions, market_gaps, quality_report


def asset(ticker, weight):
    return {"ticker": ticker, "name": ticker, "weight": weight, "group": "equity"}


def price_frame(settings, days=30):
    dates = pd.bdate_range("2023-02-01", periods=days, name="Date")
    base = np.linspace(100, 110, days)[:, None] * np.ones(len(settings.portfolio.assets))
    return pd.DataFrame(base, dates, settings.portfolio.tickers)


def recent_prices(settings):
    """Sessions of the last weeks, because hourly prices only cover two years."""
    end = pd.Timestamp.now().normalize() - pd.Timedelta(days=7)
    sessions = expected_sessions(end - pd.Timedelta(days=60), end)
    return price_frame(settings, len(sessions)).set_axis(sessions)


def offline(settings, tmp_path):
    return settings.model_copy(update={"root": tmp_path})


def test_project_config_is_valid(settings):
    assert settings.portfolio.weights.sum() == pytest.approx(1)
    assert len(settings.portfolio.tickers) == 6


@pytest.mark.parametrize(
    "assets", [[asset("A", 0.6), asset("B", 0.3)], [asset("A", 0.5), asset("A", 0.5)]]
)
def test_invalid_portfolios_are_rejected(assets):
    with pytest.raises(ValidationError):
        Portfolio(value=1, assets=assets)


@pytest.mark.parametrize("confidence", [0.0, 1.0, 99])
def test_invalid_confidence_is_rejected(settings, confidence):
    values = settings.risk.model_dump() | {"confidence": [confidence]}
    with pytest.raises(ValidationError):
        RiskSettings(**values)


def test_missing_config():
    with pytest.raises(FileNotFoundError):
        load_settings(DEFAULT_CONFIG.with_name("missing.yaml"))


def test_unfinished_day_is_dropped():
    prices = pd.DataFrame({"A": [1.0, 2.0]}, pd.to_datetime(["2024-01-02", "2024-01-03"]))
    close = dt.time(17, 45)
    during = pd.Timestamp("2024-01-03 12:00")
    after = pd.Timestamp("2024-01-03 18:00")
    assert len(drop_unfinished_day(prices, during, close)) == 1
    assert len(drop_unfinished_day(prices, after, close)) == 2


def test_short_gaps_are_filled_and_long_gaps_dropped():
    dates = pd.bdate_range("2024-01-02", periods=10)
    prices = pd.DataFrame({"A": np.arange(1.0, 11), "B": 1.0, "C": 1.0}, dates)
    prices.iloc[2:7, 0] = np.nan
    cleaned = clean_prices(prices, 3, 0.5)
    assert len(cleaned) == 8
    assert (cleaned["A"].iloc[2:5] == 2).all()


def test_simple_returns():
    returns = simple_returns(pd.DataFrame({"A": [100.0, 110.0, 99.0]}))
    np.testing.assert_allclose(returns["A"], [0.10, -0.10])


def test_quality_report_finds_gaps(settings):
    prices = price_frame(settings)
    prices.iloc[5:10, 0] = np.nan
    report = quality_report(prices, 3)
    assert report["missing_days"].iloc[0] == 5
    assert report["long_gap_flag"].tolist() == [True] + [False] * 5
    assert market_gaps(prices.drop(prices.index[12])).tolist() == [prices.index[12]]


def test_easter_is_not_a_gap():
    dates = pd.bdate_range("2023-04-03", "2023-04-14").difference(
        pd.to_datetime(["2023-04-07", "2023-04-10"])
    )
    assert market_gaps(pd.DataFrame({"A": 1.0}, dates)).empty


def test_failed_download_stops(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(loader.yf, "download", lambda *_a, **_k: pd.DataFrame())
    with pytest.raises(loader.DataError, match="No CSV fallback"):
        loader.load_prices(offline(settings, tmp_path))


def test_csv_fallback_and_cache(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(loader.yf, "download", lambda *_a, **_k: pd.DataFrame())
    local = offline(settings, tmp_path)
    csv = tmp_path / settings.data.csv_fallback
    csv.parent.mkdir(parents=True)
    expected = price_frame(settings)
    expected.to_csv(csv)
    first = loader.load_prices(local)
    csv.unlink()
    pd.testing.assert_frame_equal(first, loader.load_prices(local), check_freq=False)
    np.testing.assert_allclose(first, expected)


def test_cached_columns_follow_the_portfolio_order(settings, tmp_path):
    local = offline(settings, tmp_path)
    reversed_assets = settings.portfolio.model_copy(
        update={"assets": settings.portfolio.assets[::-1]}
    )
    cache = loader.cache_path(local)
    cache.parent.mkdir(parents=True)
    price_frame(settings).to_parquet(cache)
    prices = loader.load_prices(local.model_copy(update={"portfolio": reversed_assets}))
    assert list(prices) == settings.portfolio.tickers[::-1]


def test_failed_repair_keeps_daily_prices(settings, tmp_path, monkeypatch):
    daily = recent_prices(settings)

    def fake_download(_tickers, interval="1d", **_options):
        if interval == "1h":
            raise ConnectionError("offline")
        rows = daily.drop(daily.index[12])
        return pd.concat({"Close": rows, "Adj Close": rows}, axis=1)

    monkeypatch.setattr(loader.yf, "download", fake_download)
    assert len(loader.load_prices(offline(settings, tmp_path))) == len(daily) - 1


def test_market_gap_is_filled_from_hourly_prices(settings, tmp_path, monkeypatch):
    daily = recent_prices(settings)
    missing = daily.index[12]

    def fake_download(tickers, interval="1d", **_options):
        if interval == "1h":
            hours = pd.date_range(missing + pd.Timedelta(hours=9), periods=8, freq="h", tz="UTC")
            values = np.arange(201.0, 209.0)[:, None] * np.ones(len(tickers))
            return pd.concat({"Close": pd.DataFrame(values, hours, tickers)}, axis=1)
        rows = daily.drop(missing)
        return pd.concat({"Close": rows, "Adj Close": rows / 2}, axis=1)

    monkeypatch.setattr(loader.yf, "download", fake_download)
    local = offline(settings, tmp_path)
    loader.load_prices(local)
    prices = loader.load_prices(local)  # second call reads the cache
    np.testing.assert_allclose(prices.loc[missing], 208 / 2)
    assert prices.attrs[loader.REPAIRED] == [f"{missing:%Y-%m-%d}"]
    assert market_gaps(prices).empty


def test_missing_ticker_is_an_error(settings, tmp_path):
    path = tmp_path / "prices.csv"
    price_frame(settings).iloc[:, :5].to_csv(path)
    with pytest.raises(loader.DataError, match="4GLD"):
        loader.read_csv(path, settings.portfolio.tickers)

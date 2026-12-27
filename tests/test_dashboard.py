"""Dashboard start-up and input validation without internet."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mcrisk import pipeline
from mcrisk.data.cleaning import simple_returns

APP = Path(__file__).parents[1] / "app" / "dashboard.py"


@pytest.fixture
def app(returns, monkeypatch):
    """Dashboard with synthetic prices."""
    prices = 100 * (1 + returns).cumprod()
    prices.index = prices.index + (prices.index[0].__class__("2021-06-01") - prices.index[0])
    market = pipeline.Market(prices, prices, simple_returns(prices))
    monkeypatch.setattr(pipeline, "load_market", lambda *_a, **_k: market)
    monkeypatch.setattr("mcrisk.stress.scenarios.historical_losses", fake_history)
    return AppTest.from_file(str(APP), default_timeout=60)


def fake_history(prices, portfolio, _scenario):
    return -(prices.iloc[-1] / prices.iloc[0] - 1) * portfolio.weights * portfolio.value


def test_dashboard_starts(app):
    app.run()
    assert not app.exception
    assert not app.error
    assert [tab.label for tab in app.tabs][:3] == ["Overview", "Risk", "Backtest"]
    assert app.metric[0].value.startswith("€")


def test_dashboard_reports_short_history(app):
    app.run()
    app.sidebar.selectbox[3].set_value(1000).run()
    assert not app.exception
    assert "need 1000 daily returns" in app.error[0].value

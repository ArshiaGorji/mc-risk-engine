"""Stages behind the command line: calculate, save tables, draw charts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from mcrisk.backtest.engine import run_backtest
from mcrisk.backtest.summary import (
    breaches_per_year,
    comparison_table,
    coverage_table,
    sensitivity_table,
    traffic_light_table,
)
from mcrisk.config import Settings
from mcrisk.data.cleaning import clean_prices, simple_returns
from mcrisk.data.loader import REPAIRED, load_prices
from mcrisk.data.quality import market_gaps, quality_report
from mcrisk.optimize.walk_forward import current_weights, performance_table, walk_forward
from mcrisk.reporting import charts
from mcrisk.reporting.pdf import build_report
from mcrisk.reporting.storage import ResultStore
from mcrisk.reporting.style import apply_matplotlib_style
from mcrisk.risk.analysis import analyze_risk, convergence_tables
from mcrisk.stress.scenarios import stress_table

logger = logging.getLogger(__name__)


class Market(NamedTuple):
    """Raw prices, cleaned prices and returns."""

    raw: pd.DataFrame
    prices: pd.DataFrame
    returns: pd.DataFrame


def load_market(settings: Settings, refresh: bool = False) -> Market:
    """Load and clean prices."""
    raw = load_prices(settings, refresh)
    prices = clean_prices(raw, settings.data.max_fill_days, settings.data.min_traded_share)
    return Market(raw, prices, simple_returns(prices))


def gap_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Trading days that the daily feed missed, with their status."""
    rows = [(day, "filled from hourly data") for day in raw.attrs.get(REPAIRED, [])]
    rows += [(f"{day:%Y-%m-%d}", "missing") for day in market_gaps(raw)]
    return pd.DataFrame(rows, columns=["date", "status"])


def run_data(settings: Settings, refresh: bool = True) -> None:
    """Download prices and write the quality report."""
    market = load_market(settings, refresh)
    store = _open_store(settings)
    portfolio = settings.portfolio
    quality = quality_report(market.raw, settings.data.max_fill_days)
    for ticker in quality.index[quality["long_gap_flag"]]:
        logger.warning("%s has a gap longer than %d days", ticker, settings.data.max_fill_days)
    store.save_table("data_quality", quality)
    store.save_table("market_gaps", gap_table(market.raw))
    total = market.returns @ portfolio.weights
    store.save_chart("01_growth", charts.growth(market.prices, total, portfolio))
    volatility = charts.rolling_volatility(market.returns, total, settings)
    store.save_chart("02_rolling_volatility", volatility)
    window = market.returns.iloc[-settings.risk.lookback :]
    store.save_table("correlation", window.corr())
    store.save_chart("03_correlation", charts.correlation(window, portfolio))
    _finish(store, "data", market)


def run_risk(settings: Settings) -> None:
    """Calculate VaR, ES, contributions, limits and convergence."""
    market = load_market(settings)
    store = _open_store(settings)
    result = analyze_risk(market.returns, settings)
    convergence = convergence_tables(market.returns, settings)
    for name in ("summary", "contributions", "diversification", "limits", "parameters"):
        store.save_table(f"risk_{name}", getattr(result, name))
    store.save_table("risk_losses", result.losses, large=True)
    store.save_table("convergence", convergence)
    level = max(settings.risk.confidence)
    distribution = charts.loss_distribution(result.losses, result.summary, level)
    store.save_chart("04_loss_distribution", distribution)
    store.save_chart("05_tail_comparison", charts.tail_comparison(result.losses))
    shares = charts.risk_shares(result.contributions, settings.portfolio)
    store.save_chart("06_risk_shares", shares)
    store.save_chart("07_convergence", charts.convergence(convergence, settings))
    _finish(store, "risk", market)


def run_backtests(settings: Settings) -> None:
    """Backtest all models and test the lookback length."""
    market = load_market(settings)
    store = _open_store(settings)
    result = run_backtest(market.returns, settings)
    level = settings.backtest.traffic_light_confidence
    yearly = breaches_per_year(result.forecasts, level)
    lights = traffic_light_table(result.forecasts, settings)
    store.save_table("backtest_forecasts", result.forecasts, large=True)
    store.save_table("backtest_coverage", coverage_table(result))
    store.save_table("backtest_comparison", comparison_table(result.forecasts))
    store.save_table("backtest_breaches", yearly)
    store.save_table("backtest_traffic_light", lights, large=True)
    store.save_table("backtest_fallbacks", result.fallbacks)
    store.save_table("backtest_sensitivity", sensitivity_table(market.returns, settings))
    value = settings.portfolio.value
    store.save_chart("08_pnl_var", charts.pnl_against_var(result.forecasts, value, level))
    store.save_chart("09_breaches", charts.breaches(yearly, lights, settings))
    _finish(store, "backtest", market)


def run_stress(settings: Settings) -> None:
    """Calculate stress losses."""
    market = load_market(settings)
    store = _open_store(settings)
    table = stress_table(market.prices, settings)
    store.save_table("stress", table)
    store.save_chart("10_stress", charts.stress(table, settings.portfolio))
    _finish(store, "stress", market)


def run_optimize(settings: Settings) -> None:
    """Optimize weights and test them out of sample."""
    market = load_market(settings)
    store = _open_store(settings)
    weights = current_weights(market.returns, settings)
    result = walk_forward(market.returns, settings)
    store.save_table("optimize_weights", weights)
    store.save_table("optimize_performance", performance_table(result, settings))
    store.save_table("optimize_returns", result.returns, large=True)
    figure = charts.optimization(weights, result.returns, settings.portfolio)
    store.save_chart("11_optimization", figure)
    _finish(store, "optimize", market)


def run_report(settings: Settings) -> Path:
    """Build the PDF from saved results."""
    store = _open_store(settings)
    build_report(store, settings)
    logger.info("Report: %s", store.report)
    return store.report


def run_all(settings: Settings, refresh: bool = True) -> Path:
    """Run every stage and return the report path."""
    run_data(settings, refresh)
    for stage in (run_risk, run_backtests, run_stress, run_optimize):
        stage(settings)
    return run_report(settings)


def _open_store(settings: Settings) -> ResultStore:
    apply_matplotlib_style()
    return ResultStore(settings)


def _finish(store: ResultStore, stage: str, market: Market) -> None:
    store.mark_done(stage, market.prices.index[-1])

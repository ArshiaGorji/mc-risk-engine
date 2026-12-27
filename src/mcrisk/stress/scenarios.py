"""Historical and hypothetical stress tests. Losses are positive EUR amounts."""

from __future__ import annotations

import pandas as pd

from mcrisk.config import Asset, HistoricalScenario, HypotheticalScenario, Portfolio, Settings


def historical_losses(
    prices: pd.DataFrame, portfolio: Portfolio, scenario: HistoricalScenario
) -> pd.Series:
    """Buy-and-hold loss per asset between two closes (last close on or before each date)."""
    start, end = pd.Timestamp(scenario.start), pd.Timestamp(scenario.end)
    if start < prices.index[0] or end > prices.index[-1]:
        raise ValueError(f"{scenario.name}: price history does not cover the scenario")
    change = prices.asof(end) / prices.asof(start) - 1
    return -change[portfolio.tickers] * portfolio.weights * portfolio.value


def hypothetical_losses(portfolio: Portfolio, scenario: HypotheticalScenario) -> pd.Series:
    """Loss per asset for an instant shock."""
    losses = {
        asset.ticker: -_shock(asset, scenario) * asset.weight * portfolio.value
        for asset in portfolio.assets
    }
    return pd.Series(losses) + 0.0  # avoids -0.0


def _shock(asset: Asset, scenario: HypotheticalScenario) -> float:
    if asset.group == "equity":
        return scenario.equity_return
    if asset.group == "gold":
        return scenario.gold_return
    # First-order bond price change; convexity and spreads are ignored.
    return -(asset.duration or 0.0) * scenario.rate_shift


def stress_table(prices: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Losses by asset (rows) and scenario (columns) with a total row."""
    portfolio = settings.portfolio
    columns = {
        scenario.name: historical_losses(prices, portfolio, scenario)
        for scenario in settings.stress.historical
    }
    hypothetical = settings.stress.hypothetical
    columns[hypothetical.name] = hypothetical_losses(portfolio, hypothetical)
    table = pd.DataFrame(columns).loc[portfolio.tickers]
    table.loc["Total"] = table.sum()
    return table.rename_axis("ticker")

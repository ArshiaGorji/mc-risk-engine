"""Shared fixtures with small synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mcrisk.config import Settings, load_settings

CONFIG = Path(__file__).parents[1] / "config" / "portfolio.yaml"
TRADING_DAYS = 252


@pytest.fixture(scope="session")
def settings() -> Settings:
    """Project configuration."""
    return load_settings(CONFIG)


@pytest.fixture(scope="session")
def returns(settings: Settings) -> pd.DataFrame:
    """Synthetic fat-tailed returns for the six assets."""
    rng = np.random.default_rng(0)
    tickers = settings.portfolio.tickers
    days = 700
    scale = np.array([0.010, 0.011, 0.012, 0.003, 0.002, 0.009])
    market = rng.standard_t(5, (days, 1))
    noise = rng.standard_t(5, (days, len(tickers)))
    values = scale * (0.6 * market + 0.8 * noise) / np.sqrt(5 / 3)
    return pd.DataFrame(values, pd.bdate_range("2020-01-01", periods=days), tickers)


@pytest.fixture(scope="session")
def reference() -> tuple[np.ndarray, np.ndarray, float]:
    """Three-asset reference portfolio: weights, daily covariance, value."""
    weights = np.array([0.6, 0.3, 0.1])
    vols = np.array([0.18, 0.06, 0.15]) / np.sqrt(TRADING_DAYS)
    corr = np.array([[1, 0.10, 0.05], [0.10, 1, 0.20], [0.05, 0.20, 1]])
    return weights, corr * np.outer(vols, vols), 1_000_000.0

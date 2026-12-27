"""Stress scenarios and portfolio optimization."""

import numpy as np
import pandas as pd
import pytest

from mcrisk.config import HistoricalScenario
from mcrisk.models.base import covariance
from mcrisk.optimize.min_cvar import min_cvar_weights
from mcrisk.optimize.risk_parity import risk_parity_weights, risk_shares
from mcrisk.optimize.walk_forward import drawdowns, performance_table, walk_forward
from mcrisk.risk.measures import var_es
from mcrisk.stress.scenarios import historical_losses, hypothetical_losses


def test_hypothetical_reference(settings):
    losses = hypothetical_losses(settings.portfolio, settings.stress.hypothetical)
    assert losses.sum() == pytest.approx(1_993_000)
    assert losses["EXHA.DE"] == pytest.approx(208_000)


def test_historical_replay(settings):
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-06"])
    prices = pd.DataFrame(100.0, dates, settings.portfolio.tickers)
    prices.loc["2020-01-06", "EXSA.DE"] = 80.0
    scenario = HistoricalScenario(name="x", start="2020-01-04", end="2020-01-06")
    losses = historical_losses(prices, settings.portfolio, scenario)
    assert losses.sum() == pytest.approx(0.25 * 0.20 * 10_000_000)
    early = scenario.model_copy(update={"start": pd.Timestamp("2008-01-01").date()})
    with pytest.raises(ValueError, match="does not cover"):
        historical_losses(prices, settings.portfolio, early)


def test_min_cvar_beats_random_portfolios(returns):
    data = returns.to_numpy()
    weights = min_cvar_weights(data, 0.975, 0.4)
    assert weights.sum() == pytest.approx(1)
    assert weights.min() >= 0
    assert weights.max() <= 0.4 + 1e-9
    best = var_es(-data @ weights, 0.975)[1]
    candidates = np.random.default_rng(0).dirichlet(np.ones(6), 3_000)
    feasible = candidates[candidates.max(axis=1) <= 0.4]
    assert best <= min(var_es(-data @ w, 0.975)[1] for w in feasible) * 1.001


def test_risk_parity_equalizes_risk(returns):
    cov = covariance(returns.to_numpy())
    free = risk_parity_weights(cov, 1.0)
    np.testing.assert_allclose(risk_shares(free, cov), 1 / 6, atol=1e-5)
    capped = risk_parity_weights(cov, 0.25)
    assert free.max() > 0.25
    assert capped.max() <= 0.25 + 1e-9
    assert capped.sum() == pytest.approx(1)


def test_walk_forward_has_no_look_ahead_and_charges_costs(settings, returns):
    result = walk_forward(returns, settings)
    changed = returns.copy()
    second = result.turnover.index[1]
    changed.loc[second:] *= -3
    altered = walk_forward(changed, settings)
    past = result.returns.index < second
    pd.testing.assert_frame_equal(result.returns[past], altered.returns[past])
    decided = result.weights.xs(second, level="date")
    pd.testing.assert_frame_equal(decided, altered.weights.xs(second, level="date"))
    free = settings.model_copy(
        update={"optimize": settings.optimize.model_copy(update={"cost_bps": 0.0})}
    )
    gross = walk_forward(returns, free).returns
    assert ((1 + gross).prod() > (1 + result.returns).prod()).all()
    assert performance_table(result, settings).notna().all().all()


def test_drawdown_counts_first_day():
    data = pd.DataFrame({"a": [-0.10, 0.05, -0.20]})
    assert drawdowns(data)["a"].tolist() == pytest.approx([-0.10, -0.055, -0.244])

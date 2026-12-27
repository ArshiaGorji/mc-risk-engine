"""Risk analysis of the current portfolio with all models."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from mcrisk.config import Settings
from mcrisk.models import MODEL_NAMES, create_model
from mcrisk.models.base import RiskModel, covariance
from mcrisk.models.garch_copula import GarchCopula
from mcrisk.models.mc_student import MonteCarloStudent
from mcrisk.risk.contributions import component_es, component_var, diversification_benefit
from mcrisk.risk.convergence import convergence_study
from mcrisk.risk.limits import check_limit
from mcrisk.risk.measures import (
    SimulatedLosses,
    normal_var_es,
    simulate_losses,
    standard_errors,
    student_var_es,
    var_es,
)

ONE_DAY = 1
Simulations = dict[tuple[str, int], SimulatedLosses]


class RiskAnalysis(NamedTuple):
    """Result tables in EUR; `losses` holds 1-day simulated losses per model."""

    summary: pd.DataFrame
    contributions: pd.DataFrame
    diversification: pd.DataFrame
    limits: pd.DataFrame
    parameters: pd.DataFrame
    losses: pd.DataFrame


def model_rng(settings: Settings, name: str, horizon: int) -> np.random.Generator:
    """Independent, reproducible random stream per model and horizon."""
    return np.random.default_rng([settings.risk.seed, MODEL_NAMES.index(name), horizon])


def fit_models(
    returns: pd.DataFrame, settings: Settings, names: tuple[str, ...] = MODEL_NAMES
) -> dict[str, RiskModel]:
    """Fit the models on the latest window."""
    window = returns.to_numpy()[-settings.risk.lookback :]
    if len(window) < settings.risk.lookback:
        raise ValueError(f"need {settings.risk.lookback} daily returns, got {len(window)}")
    return {name: create_model(name, settings).fit(window) for name in names}


def analyze_risk(
    returns: pd.DataFrame, settings: Settings, names: tuple[str, ...] = MODEL_NAMES
) -> RiskAnalysis:
    """Run all risk measures for the current portfolio."""
    models = fit_models(returns, settings, names)
    weights = settings.portfolio.weights
    horizons = sorted({*settings.risk.horizons, settings.limits.horizon, ONE_DAY})
    losses = {
        (name, horizon): simulate_losses(
            model,
            weights,
            settings.risk.simulations,
            horizon,
            model_rng(settings, name, horizon),
            settings.risk.batch_size,
        )
        for name, model in models.items()
        for horizon in horizons
    }
    cov = covariance(returns.to_numpy()[-settings.risk.lookback :], settings.risk.mean_return)
    return RiskAnalysis(
        _summary(models, losses, settings),
        _contributions(losses, cov, settings),
        _diversification(models, losses, settings),
        _limits(models, losses, settings),
        _parameters(models, settings),
        _one_day_losses(losses, settings),
    )


def convergence_tables(returns: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Convergence of the two Monte Carlo models that have exact 1-day values."""
    models = fit_models(returns, settings, ("mc_normal", "mc_student"))
    weights = settings.portfolio.weights
    level = settings.convergence.confidence
    sigma = np.sqrt(weights @ models["mc_normal"].cov @ weights)
    exact = {
        "mc_normal": normal_var_es(sigma, level),
        "mc_student": student_var_es(sigma, models["mc_student"].dof, level),
    }
    tables = [
        convergence_study(
            model,
            weights,
            exact[name],
            settings.convergence,
            settings.risk.batch_size,
            model_rng(settings, name, ONE_DAY),
        ).assign(model=name)
        for name, model in models.items()
    ]
    return pd.concat(tables, ignore_index=True)


def _estimate(
    model: RiskModel, losses: SimulatedLosses, weights: np.ndarray, level: float, horizon: int
) -> tuple[float, float]:
    return model.closed_form(weights, level, horizon) or var_es(losses.total, level)


def _summary(models: dict[str, RiskModel], losses: Simulations, settings: Settings) -> pd.DataFrame:
    value = settings.portfolio.value
    rows = []
    for name, model in models.items():
        for horizon in settings.risk.horizons:
            sample = losses[name, horizon]
            for level in settings.risk.confidence:
                var, es = _estimate(model, sample, settings.portfolio.weights, level, horizon)
                errors = (np.nan, np.nan)
                if _is_monte_carlo(name, horizon):
                    errors = standard_errors(sample.total, level)
                rows.append([name, horizon, level, *(value * np.array([var, es, *errors]))])
    columns = ["model", "horizon", "confidence", "var", "es", "var_se", "es_se"]
    return pd.DataFrame(rows, columns=columns)


def _is_monte_carlo(name: str, horizon: int) -> bool:
    """Closed-form results and the 1-day historical window have no simulation error."""
    return name != "parametric" and not (name == "historical" and horizon == ONE_DAY)


def _contributions(losses: Simulations, cov: np.ndarray, settings: Settings) -> pd.DataFrame:
    """1-day contributions at the limit confidence level."""
    level = settings.limits.confidence
    portfolio = settings.portfolio
    parts = {("component_var", "parametric"): component_var(portfolio.weights, cov, level)}
    for name, horizon in losses:
        if horizon == ONE_DAY and name != "parametric":
            parts["component_es", name] = component_es(losses[name, horizon], level)
    rows = [
        [measure, model, ticker, weight, part * portfolio.value, part / values.sum()]
        for (measure, model), values in parts.items()
        for ticker, weight, part in zip(portfolio.tickers, portfolio.weights, values, strict=True)
    ]
    return pd.DataFrame(rows, columns=["measure", "model", "ticker", "weight", "value", "share"])


def _diversification(
    models: dict[str, RiskModel], losses: Simulations, settings: Settings
) -> pd.DataFrame:
    level = settings.limits.confidence
    weights = settings.portfolio.weights
    rows = []
    for (name, horizon), sample in losses.items():
        benefit = diversification_benefit(sample, level)
        exact = models[name].closed_form(weights, level, horizon)
        if exact:
            alone = [models[name].closed_form(row, level, horizon)[0] for row in np.diag(weights)]
            benefit = 1 - exact[0] / sum(alone)
        rows.append([name, horizon, level, benefit])
    return pd.DataFrame(rows, columns=["model", "horizon", "confidence", "benefit"])


def _limits(models: dict[str, RiskModel], losses: Simulations, settings: Settings) -> pd.DataFrame:
    config = settings.limits
    rows = []
    for name, model in models.items():
        sample = losses[name, config.horizon]
        weights = settings.portfolio.weights
        var, _ = _estimate(model, sample, weights, config.confidence, config.horizon)
        rows.append([name, var * settings.portfolio.value, *check_limit(var, config)])
    columns = ["model", "var", "var_share", "limit", "utilization", "status"]
    return pd.DataFrame(rows, columns=columns)


def _parameters(models: dict[str, RiskModel], settings: Settings) -> pd.DataFrame:
    """Fitted tail and volatility parameters."""
    rows = []
    for name, model in models.items():
        if isinstance(model, MonteCarloStudent):
            rows.append([name, "all", "dof", model.dof])
        if isinstance(model, GarchCopula):
            rows.append([name, "all", "copula_dof", model.copula_dof])
            for ticker, params in zip(settings.portfolio.tickers, model.params, strict=True):
                rows += [[name, ticker, key, value] for key, value in params._asdict().items()]
    return pd.DataFrame(rows, columns=["model", "ticker", "parameter", "value"])


def _one_day_losses(losses: Simulations, settings: Settings) -> pd.DataFrame:
    """Long table, because the historical sample is shorter than the simulated ones."""
    samples = {name: s.total for (name, horizon), s in losses.items() if horizon == ONE_DAY}
    return pd.concat(
        [
            pd.DataFrame({"model": name, "loss": total * settings.portfolio.value})
            for name, total in samples.items()
        ],
        ignore_index=True,
    )

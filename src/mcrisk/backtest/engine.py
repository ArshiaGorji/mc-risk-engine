"""Rolling 1-day forecasts without look-ahead."""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from mcrisk.config import Settings
from mcrisk.models import MODEL_NAMES, create_model
from mcrisk.risk.measures import simulate_losses, var_es

logger = logging.getLogger(__name__)

ONE_DAY = 1


class BlockResult(NamedTuple):
    """Forecasts of one refit block and its share of the simulated ES statistic."""

    rows: list[tuple]
    exceedance: np.ndarray  # (models, confidences, es_test_simulations)
    fallbacks: list[tuple[int, str, int]]  # day, model, asset


class BacktestResult(NamedTuple):
    """All forecasts and the simulated null distribution of the ES test."""

    forecasts: pd.DataFrame
    exceedance: dict[tuple[str, float], np.ndarray]
    fallbacks: pd.DataFrame  # EWMA replacements by refit date and asset


def run_backtest(
    returns: pd.DataFrame,
    settings: Settings,
    models: tuple[str, ...] = MODEL_NAMES,
    lookback: int | None = None,
    first_day: int | None = None,
) -> BacktestResult:
    """Forecast every day from `first_day` on; losses are fractions of fund value."""
    lookback = lookback or settings.risk.lookback
    start = max(first_day or lookback, lookback)
    if start >= len(returns):
        raise ValueError(f"backtest needs more than {start} daily returns, got {len(returns)}")
    step = settings.backtest.refit_days
    blocks = [range(i, min(i + step, len(returns))) for i in range(start, len(returns), step)]
    values = returns.to_numpy()
    logger.info("Backtest: %d days, lookback %d", len(returns) - start, lookback)
    # Blocks and seeds are fixed, so results do not depend on the number of workers.
    results = Parallel(n_jobs=settings.backtest.workers)(
        delayed(_run_block)(values, days, models, lookback, settings) for days in blocks
    )
    columns = ["day", "model", "confidence", "var", "es", "loss"]
    table = pd.DataFrame([row for block in results for row in block.rows], columns=columns)
    table.insert(0, "date", returns.index[table.pop("day")])
    totals = sum(block.exceedance for block in results)
    exceedance = {
        (model, level): totals[i, j]
        for i, model in enumerate(models)
        for j, level in enumerate(settings.risk.confidence)
    }
    return BacktestResult(table, exceedance, _fallback_table(results, returns))


def _fallback_table(results: list[BlockResult], returns: pd.DataFrame) -> pd.DataFrame:
    """Collect and log EWMA replacements reported by the workers."""
    rows = [
        (returns.index[day], model, returns.columns[asset])
        for block in results
        for day, model, asset in block.fallbacks
    ]
    for date, _, ticker in rows:
        logger.info("EWMA used for %s from %s", ticker, date.date())
    if rows:
        logger.warning("GARCH fits replaced by EWMA in the backtest: %d", len(rows))
    return pd.DataFrame(rows, columns=["date", "model", "ticker"])


def _run_block(
    returns: np.ndarray, days: range, models: tuple[str, ...], lookback: int, settings: Settings
) -> BlockResult:
    """Fit on the first day of the block, then update daily."""
    config = settings.backtest
    levels = settings.risk.confidence
    weights = settings.portfolio.weights
    rows = []
    fallbacks = []
    exceedance = np.zeros((len(models), len(levels), config.es_test_simulations))
    for i, name in enumerate(models):
        model = create_model(name, settings)
        for day in days:
            window = returns[day - lookback : day]  # ends the day before the forecast
            if day == days[0]:
                model.fit(window)
                fallbacks += [(day, name, asset) for asset in model.fallback_assets]
            else:
                model.update(window)
            seed = [settings.risk.seed, lookback, MODEL_NAMES.index(name), day]
            rng = np.random.default_rng(seed)
            losses = simulate_losses(
                model, weights, config.simulations, ONE_DAY, rng, settings.risk.batch_size
            ).total
            draws = rng.choice(losses, config.es_test_simulations)
            realized = -float(returns[day] @ weights)
            for j, level in enumerate(levels):
                exact = model.closed_form(weights, level, ONE_DAY)
                var, es = exact or var_es(losses, level)
                rows.append((day, name, level, var, es, realized))
                exceedance[i, j] += np.where(draws > var, draws / es, 0)
    return BlockResult(rows, exceedance, fallbacks)

"""Out-of-sample comparison of allocation rules."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd

from mcrisk.config import Settings
from mcrisk.models.base import covariance
from mcrisk.optimize.min_cvar import min_cvar_weights
from mcrisk.optimize.risk_parity import risk_parity_weights
from mcrisk.risk.measures import var_es

STRATEGY_LABELS = {
    "policy": "Policy portfolio",
    "equal_weight": "Equal weight",
    "min_cvar": "Minimum CVaR",
    "risk_parity": "Risk parity",
}
BASIS_POINT = 1e-4

Rule = Callable[[np.ndarray], np.ndarray]


class WalkForwardResult(NamedTuple):
    """Daily net returns, target weights and traded value per strategy."""

    returns: pd.DataFrame
    weights: pd.DataFrame
    turnover: pd.DataFrame


def allocation_rules(settings: Settings) -> dict[str, Rule]:
    """Map each strategy to a function from past returns to target weights."""
    config = settings.optimize
    policy = settings.portfolio.weights
    mean = settings.risk.mean_return
    return {
        "policy": lambda _: policy,
        "equal_weight": lambda past: np.full(past.shape[1], 1 / past.shape[1]),
        "min_cvar": lambda past: min_cvar_weights(past, config.confidence, config.max_weight),
        "risk_parity": lambda past: risk_parity_weights(covariance(past, mean), config.max_weight),
    }


def current_weights(returns: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Weights of each rule from the latest window."""
    past = returns.to_numpy()[-settings.optimize.window :]
    rules = allocation_rules(settings)
    table = pd.DataFrame({name: rule(past) for name, rule in rules.items()}, returns.columns)
    return table.rename_axis("ticker")


def rebalance_days(index: pd.DatetimeIndex, window: int) -> np.ndarray:
    """Positions of the first trading day of each quarter after the first window."""
    quarter = index.to_period("Q")
    first = np.flatnonzero(quarter[1:] != quarter[:-1]) + 1
    return first[first >= window]


def walk_forward(returns: pd.DataFrame, settings: Settings) -> WalkForwardResult:
    """Rebalance quarterly on past data only; the initial purchase is free for all."""
    window = settings.optimize.window
    cost_rate = settings.optimize.cost_bps * BASIS_POINT
    days = rebalance_days(returns.index, window)
    if len(days) == 0:
        raise ValueError(f"walk-forward test needs more than {window} daily returns")
    values = returns.to_numpy()
    ends = [*days[1:], len(values)]
    net, weights, turnover = {}, {}, {}
    for name, rule in allocation_rules(settings).items():
        held = None
        segments, targets, traded = [], [], []
        for start, end in zip(days, ends, strict=True):
            target = rule(values[start - window : start])
            traded.append(0.0 if held is None else np.abs(target - held).sum())
            daily, held = _hold(values[start:end], target)
            daily[0] = (1 + daily[0]) * (1 - traded[-1] * cost_rate) - 1
            segments.append(daily)
            targets.append(target)
        net[name] = np.concatenate(segments)
        weights[name] = pd.DataFrame(targets, returns.index[days], returns.columns)
        turnover[name] = traded
    return WalkForwardResult(
        pd.DataFrame(net, returns.index[days[0] :]),
        pd.concat(weights, names=["strategy", "date"]),
        pd.DataFrame(turnover, returns.index[days]),
    )


def _hold(returns: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily returns and final drifted weights without trading."""
    positions = np.cumprod(1 + returns, axis=0) * target
    value = np.concatenate([[1.0], positions.sum(axis=1)])
    return value[1:] / value[:-1] - 1, positions[-1] / value[-1]


def drawdowns(returns: pd.DataFrame) -> pd.DataFrame:
    """Loss from the running peak, including the starting value."""
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax().clip(lower=1) - 1


def performance_table(result: WalkForwardResult, settings: Settings) -> pd.DataFrame:
    """Out-of-sample statistics per strategy, net of costs."""
    trading_days = settings.reporting.trading_days
    years = len(result.returns) / trading_days
    rows = {
        name: {
            "annual_return": (1 + series).prod() ** (1 / years) - 1,
            "annual_volatility": series.std() * np.sqrt(trading_days),
            "daily_es": var_es(-series.to_numpy(), settings.optimize.confidence)[1],
            "max_drawdown": -drawdowns(result.returns[[name]]).min().iloc[0],
            "annual_turnover": result.turnover[name].sum() / years,
        }
        for name, series in result.returns.items()
    }
    return pd.DataFrame(rows).T.rename_axis("strategy")

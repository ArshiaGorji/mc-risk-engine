"""Validated project settings."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WEIGHT_TOLERANCE = 1e-6
DEFAULT_CONFIG = Path("config/portfolio.yaml")

Probability = Annotated[float, Field(gt=0, lt=1)]
PositiveInt = Annotated[int, Field(gt=0)]
Group = Literal["equity", "bond", "gold"]


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Asset(_Section):
    """One portfolio position."""

    ticker: str = Field(min_length=1)
    name: str = Field(min_length=1)
    weight: float = Field(ge=0, le=1)
    group: Group
    duration: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _bond_needs_duration(self) -> Asset:
        if self.group == "bond" and self.duration is None:
            raise ValueError(f"{self.ticker}: bonds need a duration")
        return self


class Portfolio(_Section):
    """Fund value and fixed weights."""

    value: float = Field(gt=0)
    assets: tuple[Asset, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_assets(self) -> Portfolio:
        tickers = [a.ticker for a in self.assets]
        if len(set(tickers)) != len(tickers):
            raise ValueError("duplicate tickers in portfolio")
        total = sum(a.weight for a in self.assets)
        if abs(total - 1) > WEIGHT_TOLERANCE:
            raise ValueError(f"weights must sum to 1, got {total:.4f}")
        return self

    @property
    def tickers(self) -> list[str]:
        """Tickers in portfolio order."""
        return [a.ticker for a in self.assets]

    @property
    def names(self) -> dict[str, str]:
        """Display name per ticker."""
        return {a.ticker: a.name for a in self.assets}

    @property
    def groups(self) -> dict[str, str]:
        """Asset group per ticker."""
        return {a.ticker: a.group for a in self.assets}

    @property
    def weights(self) -> np.ndarray:
        """Weights in portfolio order."""
        return np.array([a.weight for a in self.assets])


class DataSettings(_Section):
    """Price download and cleaning."""

    start: dt.date
    end: dt.date | None = None
    cache_dir: Path
    csv_fallback: Path
    max_fill_days: int = Field(ge=0)
    min_traded_share: float = Field(ge=0, le=1)
    timezone: str
    market_close: dt.time


class RiskSettings(_Section):
    """Main risk run."""

    confidence: tuple[Probability, ...] = Field(min_length=1)
    horizons: tuple[PositiveInt, ...] = Field(min_length=1)
    simulations: PositiveInt
    batch_size: int = Field(ge=1000)
    lookback: int = Field(ge=100)
    mean_return: float
    seed: int = Field(ge=0)


class ModelSettings(_Section):
    """Model parameters."""

    block_length: PositiveInt
    dof_bounds: tuple[float, float]
    ewma_lambda: Probability

    @field_validator("dof_bounds")
    @classmethod
    def _finite_variance(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 2 < value[0] < value[1]:
            raise ValueError("degrees-of-freedom bounds must satisfy 2 < low < high")
        return value


class ConvergenceSettings(_Section):
    """Convergence study."""

    sizes: tuple[PositiveInt, ...]
    repeats: int = Field(ge=2)
    confidence: Probability


class BacktestSettings(_Section):
    """Rolling backtest."""

    simulations: PositiveInt
    refit_days: PositiveInt
    es_test_simulations: PositiveInt
    traffic_light_window: PositiveInt
    traffic_light_confidence: Probability
    yellow_from: PositiveInt
    red_from: PositiveInt
    sensitivity_lookbacks: tuple[PositiveInt, ...]
    significance: Probability
    workers: int


class LimitSettings(_Section):
    """Fund risk limit."""

    max_var: Probability
    warning: Probability
    confidence: Probability
    horizon: PositiveInt


class HistoricalScenario(_Section):
    """Replay between two closing dates."""

    name: str
    start: dt.date
    end: dt.date


class HypotheticalScenario(_Section):
    """Instant shock by asset group."""

    name: str
    equity_return: float
    rate_shift: float
    gold_return: float


class StressSettings(_Section):
    """Stress scenarios."""

    historical: tuple[HistoricalScenario, ...]
    hypothetical: HypotheticalScenario


class OptimizeSettings(_Section):
    """Portfolio optimization."""

    confidence: Probability
    max_weight: float = Field(gt=0, le=1)
    window: PositiveInt
    cost_bps: float = Field(ge=0)


class ReportingSettings(_Section):
    """Output location and display windows."""

    output_dir: Path
    volatility_window: PositiveInt
    trading_days: PositiveInt


class Settings(_Section):
    """All settings of one run."""

    portfolio: Portfolio
    data: DataSettings
    risk: RiskSettings
    models: ModelSettings
    convergence: ConvergenceSettings
    backtest: BacktestSettings
    limits: LimitSettings
    stress: StressSettings
    optimize: OptimizeSettings
    reporting: ReportingSettings
    root: Path = Path(".")

    @model_validator(mode="after")
    def _check_cap(self) -> Settings:
        if self.optimize.max_weight * len(self.portfolio.assets) < 1:
            raise ValueError("optimize.max_weight is too low for a fully invested portfolio")
        return self

    @model_validator(mode="after")
    def _check_levels(self) -> Settings:
        needed = {self.limits.confidence, self.backtest.traffic_light_confidence}
        if not needed <= set(self.risk.confidence):
            raise ValueError(f"risk.confidence must include {sorted(needed)}")
        if not {1, self.limits.horizon} <= set(self.risk.horizons):
            raise ValueError(f"risk.horizons must include 1 and {self.limits.horizon}")
        return self

    def path(self, relative: Path) -> Path:
        """Resolve a path against the project folder."""
        return relative if relative.is_absolute() else self.root / relative


def load_settings(path: Path = DEFAULT_CONFIG) -> Settings:
    """Read and validate the YAML configuration."""
    if not path.is_file():
        raise FileNotFoundError(f"configuration not found: {path.resolve()}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings(**raw, root=path.resolve().parent.parent)

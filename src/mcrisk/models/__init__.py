"""Risk models behind one interface."""

from __future__ import annotations

from mcrisk.config import Settings
from mcrisk.models.base import RiskModel
from mcrisk.models.garch_copula import GarchCopula
from mcrisk.models.historical import HistoricalSimulation
from mcrisk.models.mc_normal import MonteCarloNormal
from mcrisk.models.mc_student import MonteCarloStudent
from mcrisk.models.parametric import ParametricNormal

MODEL_LABELS = {
    "historical": "Historical simulation",
    "parametric": "Parametric normal",
    "mc_normal": "Monte Carlo normal",
    "mc_student": "Monte Carlo Student-t",
    "garch_copula": "GARCH + t-copula",
}
MODEL_NAMES = tuple(MODEL_LABELS)


def create_model(name: str, settings: Settings) -> RiskModel:
    """Build an unfitted model from the settings."""
    mean = settings.risk.mean_return
    params = settings.models
    match name:
        case "historical":
            return HistoricalSimulation(params.block_length)
        case "parametric":
            return ParametricNormal(mean)
        case "mc_normal":
            return MonteCarloNormal(mean)
        case "mc_student":
            return MonteCarloStudent(params.dof_bounds, mean)
        case "garch_copula":
            return GarchCopula(params.dof_bounds, params.ewma_lambda, mean)
    raise ValueError(f"unknown model: {name}")

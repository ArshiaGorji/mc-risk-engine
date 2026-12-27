"""Historical simulation."""

from __future__ import annotations

from typing import Self

import numpy as np

from mcrisk.models.base import RiskModel


class HistoricalSimulation(RiskModel):
    """Empirical window for 1 day, block bootstrap for longer horizons."""

    def __init__(self, block_length: int) -> None:
        self.block_length = block_length

    def fit(self, returns: np.ndarray) -> Self:
        """Store the window."""
        self.window = returns
        return self

    def sample_size(self, n: int, horizon: int) -> int:
        """The 1-day sample is the window itself."""
        return len(self.window) if horizon == 1 else n

    def simulate(self, n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        """Return the window itself for 1 day (n is not used), else bootstrap paths."""
        if horizon == 1:
            return self.window[:, None, :]
        blocks = -(-horizon // self.block_length)
        starts = rng.integers(0, len(self.window) - self.block_length + 1, size=(n, blocks))
        days = starts[:, :, None] + np.arange(self.block_length)
        return self.window[days.reshape(n, -1)[:, :horizon]]

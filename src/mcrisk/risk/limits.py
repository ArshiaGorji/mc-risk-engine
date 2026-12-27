"""Fund risk limit."""

from __future__ import annotations

from typing import NamedTuple

from mcrisk.config import LimitSettings


class LimitStatus(NamedTuple):
    """Result of the limit check."""

    var_share: float
    limit: float
    utilization: float
    status: str


def check_limit(var_share: float, settings: LimitSettings) -> LimitStatus:
    """Compare VaR (share of fund value) with the UCITS absolute VaR limit."""
    utilization = var_share / settings.max_var
    if utilization > 1:
        status = "breach"
    elif utilization >= settings.warning:
        status = "warning"
    else:
        status = "ok"
    return LimitStatus(var_share, settings.max_var, utilization, status)

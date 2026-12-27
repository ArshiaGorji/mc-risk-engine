"""Shared colors, labels and number formats."""

from __future__ import annotations

import matplotlib as mpl

from mcrisk.models import MODEL_LABELS

# Validated colorblind-safe order; lines also differ by label or dash.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MODEL_COLORS = dict(zip(MODEL_LABELS, PALETTE, strict=False))
STRATEGY_COLORS = dict(
    zip(("policy", "equal_weight", "min_cvar", "risk_parity"), PALETTE, strict=False)
)
ZONE_COLORS = {"green": "#0aac23", "yellow": "#fbb315", "red": "#dc3c3d"}
DIVERGING = ("#257de0", "#efefef", "#ec4647")
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
LIGHT_FILL = "#9dc8f7"
MEDIUM_FILL = "#519ced"


def asset_colors(tickers: list[str]) -> dict[str, str]:
    """Fixed color per asset; more assets than colors share the muted tone."""
    colors = [*PALETTE, *[MUTED] * len(tickers)]
    return dict(zip(tickers, colors, strict=False))


def eur(value: float) -> str:
    """Whole EUR amount, for example €1,234."""
    sign = "-" if round(value) < 0 else ""
    return f"{sign}€{abs(value):,.0f}"


def eur_thousands(value: float, _position: int = 0) -> str:
    """Axis label in thousand EUR."""
    if value == 0:
        return "€0"
    sign = "-" if value < 0 else ""
    return f"{sign}€{abs(value) / 1e3:,.0f}k"


def percent(value: float, digits: int = 1) -> str:
    """Percentage with fixed digits."""
    return f"{value:.{digits}%}"


def level_name(confidence: float) -> str:
    """Confidence level without trailing zeros, for example 97.5%."""
    return f"{confidence * 100:g}%"


def p_value(value: float) -> str:
    """Rounded p-value."""
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def apply_matplotlib_style() -> None:
    """Set one look for all static charts."""
    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 160,
        }
    )

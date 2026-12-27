"""Interactive Plotly charts for the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from mcrisk.config import Portfolio
from mcrisk.models import MODEL_LABELS
from mcrisk.optimize.walk_forward import STRATEGY_LABELS, drawdowns
from mcrisk.reporting.style import (
    AXIS,
    DIVERGING,
    GRID,
    INK,
    LIGHT_FILL,
    MEDIUM_FILL,
    MUTED,
    STRATEGY_COLORS,
    ZONE_COLORS,
    asset_colors,
    eur,
)

HEIGHT = 420
BINS = 80
RANGE_QUANTILE = 0.9995


def _figure(title: str, y_format: str = "", x_format: str = "") -> go.Figure:
    """Empty figure with the shared look."""
    figure = go.Figure()
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zerolinecolor": AXIS, "color": MUTED}
    figure.update_layout(
        title={"text": title, "font": {"size": 16, "color": INK}, "y": 0.97, "yanchor": "top"},
        height=HEIGHT,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": INK},
        margin={"l": 10, "r": 10, "t": 90, "b": 10},
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "font": {"color": INK}},
        xaxis=axis | {"tickformat": x_format},
        yaxis=axis | {"tickformat": y_format},
    )
    return figure


def _euro_axis(figure: go.Figure, axis: str) -> go.Figure:
    figure.update_layout({f"{axis}axis": {"tickprefix": "€", "tickformat": ",.0f"}})
    return figure


def asset_lines(
    data: pd.DataFrame, total: pd.Series, portfolio: Portfolio, title: str, y_format: str
) -> go.Figure:
    """One line per asset plus the portfolio."""
    figure = _figure(title, y_format)
    colors = asset_colors(portfolio.tickers)
    for ticker in data:
        line = {"color": colors[ticker], "width": 1.3}
        figure.add_scatter(x=data.index, y=data[ticker], name=portfolio.names[ticker], line=line)
    line = {"color": INK, "width": 2.6}
    figure.add_scatter(x=total.index, y=total, name="Portfolio", line=line)
    return figure.update_layout(hovermode="x unified")


def share_bars(contributions: pd.DataFrame, portfolio: Portfolio) -> go.Figure:
    """Capital share against share of normal VaR."""
    data = contributions[contributions["measure"] == "component_var"].iloc[::-1]
    names = [portfolio.names[t] for t in data["ticker"]]
    figure = _figure("Capital share vs share of 1-day normal VaR", x_format=".0%")
    for label, column, color in (("Risk", "share", INK), ("Capital", "weight", LIGHT_FILL)):
        figure.add_bar(
            y=names,
            x=data[column],
            name=label,
            orientation="h",
            marker_color=color,
            texttemplate="%{x:.1%}",
        )
    return figure.update_layout(barmode="group")


def loss_histogram(losses: pd.Series, var: float, es: float, title: str) -> go.Figure:
    """Loss distribution with VaR and ES lines."""
    limit = losses.abs().quantile(RANGE_QUANTILE)
    counts, edges = np.histogram(losses, bins=np.linspace(-limit, limit, BINS))
    centers = (edges[1:] + edges[:-1]) / 2
    figure = _figure(title, y_format=".1%")
    figure.add_bar(
        x=centers, y=counts / len(losses), marker_color=MEDIUM_FILL, name="Share of runs"
    )
    for label, value, dash, side in (("VaR", var, "solid", "left"), ("ES", es, "dash", "right")):
        figure.add_vline(
            x=value,
            line={"color": INK, "dash": dash},
            annotation_text=f"{label} {eur(value)}",
            annotation_position=f"top {side}",
        )
    figure.update_layout(showlegend=False, bargap=0, xaxis_title="1-day loss (negative = gain)")
    return _euro_axis(figure, "x")


def model_bars(summary: pd.DataFrame) -> go.Figure:
    """VaR and ES of all models."""
    labels = [MODEL_LABELS[m] for m in summary["model"]]
    figure = _figure("VaR and ES by model")
    for column, color in (("var", LIGHT_FILL), ("es", INK)):
        figure.add_bar(
            x=labels,
            y=summary[column],
            name=column.replace("var", "VaR").replace("es", "ES"),
            marker_color=color,
            texttemplate="€%{y:,.0f}",
        )
    return _euro_axis(figure.update_layout(barmode="group"), "y")


def pnl_against_var(forecasts: pd.DataFrame, value: float) -> go.Figure:
    """Daily P&L of one model with VaR line and breaches."""
    pnl, line = -forecasts["loss"] * value, -forecasts["var"] * value
    breach = pnl < line
    dates = forecasts["date"]
    figure = _figure(f"Daily P&L against VaR: {breach.sum()} breaches in {len(forecasts):,} days")
    figure.add_bar(x=dates, y=pnl, name="Daily P&L", marker={"color": MEDIUM_FILL, "line_width": 0})
    figure.add_scatter(x=dates, y=line, name="VaR", line={"color": INK, "width": 1.3})
    marker = {"color": ZONE_COLORS["red"], "size": 7}
    figure.add_scatter(x=dates[breach], y=pnl[breach], name="Breach", mode="markers", marker=marker)
    return _euro_axis(figure, "y")


def stress_bars(table: pd.DataFrame, portfolio: Portfolio, scenario: str) -> go.Figure:
    """Loss by asset for one scenario."""
    losses = table[scenario].drop("Total").iloc[::-1]
    colors = [DIVERGING[2] if v > 0 else DIVERGING[0] for v in losses]
    figure = _figure(f"{scenario}: total loss {eur(table.loc['Total', scenario])}")
    figure.add_bar(
        y=[portfolio.names[t] for t in losses.index],
        x=losses,
        orientation="h",
        marker_color=colors,
        text=[eur(v) for v in losses],
    )
    return _euro_axis(figure.update_layout(showlegend=False), "x")


def weight_bars(weights: pd.DataFrame, portfolio: Portfolio) -> go.Figure:
    """Policy and optimized weights."""
    figure = _figure("Weights from the latest window", ".0%")
    names = [portfolio.names[t] for t in weights.index]
    for strategy in weights:
        figure.add_bar(
            x=names,
            y=weights[strategy],
            name=STRATEGY_LABELS[strategy],
            marker_color=STRATEGY_COLORS[strategy],
            texttemplate="%{y:.0%}",
            textposition="outside",
            textangle=0,
        )
    return figure.update_layout(barmode="group")


def drawdown_lines(returns: pd.DataFrame) -> go.Figure:
    """Out-of-sample drawdowns."""
    figure = _figure("Out-of-sample drawdown, net of costs", ".0%")
    for strategy, depth in drawdowns(returns).items():
        line = {"color": STRATEGY_COLORS[strategy], "width": 1.3}
        figure.add_scatter(x=depth.index, y=depth, name=STRATEGY_LABELS[strategy], line=line)
    return figure.update_layout(hovermode="x unified")


def correlation_heatmap(matrix: pd.DataFrame, portfolio: Portfolio) -> go.Figure:
    """Correlation matrix."""
    names = [portfolio.names[t] for t in matrix]
    scale = [[i / 2, color] for i, color in enumerate(DIVERGING)]
    figure = _figure("Correlation of daily returns in the lookback window")
    figure.add_heatmap(
        x=names, y=names, z=matrix, zmin=-1, zmax=1, colorscale=scale, texttemplate="%{z:.2f}"
    )
    return figure.update_layout(yaxis_autorange="reversed")

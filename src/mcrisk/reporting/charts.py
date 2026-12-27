"""Static charts for the output folder, the PDF and the README."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    PercentFormatter,
)

from mcrisk.config import Portfolio, Settings
from mcrisk.models import MODEL_LABELS
from mcrisk.optimize.walk_forward import STRATEGY_LABELS, drawdowns
from mcrisk.reporting.style import (
    DIVERGING,
    INK,
    LIGHT_FILL,
    MEDIUM_FILL,
    MODEL_COLORS,
    MUTED,
    STRATEGY_COLORS,
    ZONE_COLORS,
    asset_colors,
    eur,
    eur_thousands,
    level_name,
    percent,
)

WIDE = (9, 4.2)
TALL = (9, 6)
SQUARE = (6.5, 5.2)
HISTOGRAM_BINS = 120
HISTOGRAM_QUANTILE = 0.9995
TAIL_START = 0.90
TAIL_END = 0.9999  # beyond this the simulated curve is mostly noise
TAIL_MODELS = ("historical", "mc_normal", "mc_student")
TIMELINE_DAYS = 5  # wide enough to cover weekends and holidays
PNL_MODELS = ("historical", "garch_copula")
THOUSANDS = FuncFormatter(eur_thousands)


def growth(prices: pd.DataFrame, returns: pd.Series, portfolio: Portfolio) -> Figure:
    """Growth of 100 EUR per asset and for the daily rebalanced portfolio."""
    figure, axis = plt.subplots(figsize=WIDE)
    indexed = prices / prices.iloc[0] * 100
    _asset_lines(axis, indexed, portfolio)
    wealth = 100 * (1 + returns).cumprod()
    axis.plot(wealth, color=INK, linewidth=2.4, label="Portfolio")
    axis.set(title="Growth of €100 (dividends reinvested)", ylabel="EUR")
    axis.legend(ncols=2, loc="upper left")
    return figure


def rolling_volatility(
    returns: pd.DataFrame, portfolio_returns: pd.Series, settings: Settings
) -> Figure:
    """Annualized rolling volatility."""
    window = settings.reporting.volatility_window
    scale = np.sqrt(settings.reporting.trading_days)
    figure, axis = plt.subplots(figsize=WIDE)
    _asset_lines(axis, returns.rolling(window).std() * scale, settings.portfolio)
    total = portfolio_returns.rolling(window).std() * scale
    axis.plot(total, color=INK, linewidth=2.4, label="Portfolio")
    axis.set(title=f"Rolling {window}-day volatility, annualized", ylabel="Volatility")
    axis.yaxis.set_major_formatter(PercentFormatter(1, 0))
    axis.legend(ncols=2, loc="upper right")
    return figure


def correlation(returns: pd.DataFrame, portfolio: Portfolio) -> Figure:
    """Correlation heatmap of the lookback window."""
    matrix = returns.corr()
    labels = [portfolio.names[t] for t in matrix]
    figure, axis = plt.subplots(figsize=SQUARE)
    colors = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    axis.imshow(matrix, cmap=colors, vmin=-1, vmax=1)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        axis.text(j, i, f"{value:.2f}", ha="center", va="center", color=INK)
    axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title(f"Correlation of daily returns, last {len(returns)} days")
    axis.grid(False)
    axis.spines[:].set_visible(False)
    return figure


def loss_distribution(losses: pd.DataFrame, summary: pd.DataFrame, confidence: float) -> Figure:
    """1-day loss histogram with VaR and ES for every model."""
    names = list(losses["model"].unique())
    limit = losses["loss"].abs().quantile(HISTOGRAM_QUANTILE)
    bins = np.linspace(-limit, limit, HISTOGRAM_BINS // 2)
    figure, axes = plt.subplots(len(names), 1, figsize=(9, 1.5 * len(names) + 0.6), sharex=True)
    for axis, name in zip(np.atleast_1d(axes), names, strict=True):
        sample = losses.loc[losses["model"] == name, "loss"]
        axis.hist(
            sample, bins=bins, weights=np.full(len(sample), 1 / len(sample)), color=LIGHT_FILL
        )
        var, es = _var_es_row(summary, name, 1, confidence)
        axis.axvline(var, color=INK, linewidth=1.4)
        axis.axvline(es, color=INK, linewidth=1.4, linestyle="--")
        axis.set_title(f"{MODEL_LABELS[name]}: VaR {eur(var)} (solid), ES {eur(es)} (dashed)")
        axis.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        axis.yaxis.set_major_formatter(PercentFormatter(1, 0))
    axis.xaxis.set_major_formatter(THOUSANDS)
    axis.set_xlabel("1-day loss (negative = gain)")
    figure.suptitle(
        f"Simulated 1-day losses with {level_name(confidence)} VaR and ES", x=0.01, ha="left"
    )
    return figure


def tail_comparison(losses: pd.DataFrame) -> Figure:
    """Probability of exceeding a loss, on a log scale."""
    figure, axis = plt.subplots(figsize=WIDE)
    styles = {"historical": "", "mc_normal": "-", "mc_student": "-"}
    for name in TAIL_MODELS:
        sample = np.sort(losses.loc[losses["model"] == name, "loss"])
        probability = 1 - np.arange(len(sample)) / len(sample)
        tail = (probability <= 1 - TAIL_START) & (probability >= 1 - TAIL_END)
        marker = "o" if name == "historical" else None
        axis.plot(
            sample[tail],
            probability[tail],
            linestyle=styles[name],
            marker=marker,
            markersize=4,
            color=MODEL_COLORS[name],
            label=MODEL_LABELS[name],
        )
    axis.set_yscale("log")
    axis.xaxis.set_major_formatter(THOUSANDS)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda p, _: f"{p * 100:g}%"))
    axis.set(
        title="Tail comparison: probability of a larger 1-day loss",
        xlabel="1-day loss",
        ylabel="Probability (log scale)",
    )
    axis.legend(loc="upper right")
    return figure


def risk_shares(contributions: pd.DataFrame, portfolio: Portfolio) -> Figure:
    """Capital share against share of normal VaR."""
    data = contributions[contributions["measure"] == "component_var"].iloc[::-1]
    position = np.arange(len(data))
    height = 0.36
    figure, axis = plt.subplots(figsize=WIDE)
    series = [("Capital share", data["weight"], LIGHT_FILL), ("Risk share", data["share"], INK)]
    for offset, (label, values, color) in zip((height / 2, -height / 2), series, strict=True):
        bars = axis.barh(position + offset, values, height * 0.92, color=color, label=label)
        axis.bar_label(bars, [percent(v) for v in values], padding=3, fontsize=8)
    axis.set_yticks(position, [portfolio.names[t] for t in data["ticker"]])
    axis.xaxis.set_major_formatter(PercentFormatter(1, 0))
    axis.set_title("Capital share vs share of 1-day normal VaR")
    axis.margins(x=0.08)
    axis.grid(axis="y", visible=False)
    axis.legend(loc="lower right")
    return figure


def convergence(table: pd.DataFrame, settings: Settings) -> Figure:
    """Estimates with error bands, and error size against 1/sqrt(N)."""
    value = settings.portfolio.value
    level = level_name(settings.convergence.confidence)
    figure, (left, right) = plt.subplots(1, 2, figsize=WIDE)
    for name, data in table.groupby("model", sort=False):
        size, color, label = data["simulations"], MODEL_COLORS[name], MODEL_LABELS[name]
        middle, band = data["var"] * value, 2 * data["var_std"] * value
        left.fill_between(size, middle - band, middle + band, color=color, alpha=0.2, linewidth=0)
        left.plot(size, middle, color=color, marker="o", markersize=4, label=label)
        left.axhline(data["var_exact"].iloc[0] * value, color=MUTED, linewidth=0.9, linestyle="--")
        right.plot(size, data["var_rmse"], color=color, marker="o", markersize=4, label=label)
    first = table.iloc[0]
    theory = first["var_rmse"] * np.sqrt(first["simulations"] / size)
    right.plot(size, theory, color=MUTED, linestyle="--", linewidth=1, label="1/√N")
    left.set(title=f"1-day {level} VaR, ±2 standard errors", xlabel="Simulations", xscale="log")
    left.yaxis.set_major_formatter(THOUSANDS)
    right.set(title="Relative VaR error (RMSE)", xlabel="Simulations", xscale="log", yscale="log")
    right.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 100:g}%"))
    right.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    right.yaxis.set_minor_formatter(NullFormatter())
    left.legend(loc="upper right")
    right.legend()
    return figure


def pnl_against_var(forecasts: pd.DataFrame, value: float, confidence: float) -> Figure:
    """Daily P&L with VaR line and marked breaches."""
    data = forecasts[np.isclose(forecasts["confidence"], confidence)]
    names = [m for m in PNL_MODELS if m in set(data["model"])] or list(data["model"].unique())[:1]
    figure, axes = plt.subplots(len(names), 1, figsize=TALL, sharex=True, sharey=True)
    for axis, name in zip(np.atleast_1d(axes), names, strict=True):
        model = data[data["model"] == name]
        pnl, line = -model["loss"] * value, -model["var"] * value
        breach = pnl < line
        axis.bar(model["date"], pnl, width=1.5, color=MEDIUM_FILL, label="Daily P&L")
        axis.plot(model["date"], line, color=INK, linewidth=1.1, label="VaR")
        axis.scatter(
            model["date"][breach],
            pnl[breach],
            s=16,
            color=ZONE_COLORS["red"],
            zorder=3,
            label="Breach",
        )
        axis.set_title(f"{MODEL_LABELS[name]}: {breach.sum()} breaches in {len(model):,} days")
        axis.yaxis.set_major_formatter(THOUSANDS)
    np.atleast_1d(axes)[0].legend(ncols=3, loc="lower right")
    figure.suptitle(f"Daily P&L against 1-day {level_name(confidence)} VaR", x=0.01, ha="left")
    return figure


def breaches(yearly: pd.DataFrame, lights: pd.DataFrame, settings: Settings) -> Figure:
    """Breaches per year and Basel traffic-light timeline."""
    models = [c for c in yearly if c != "days"]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=TALL, height_ratios=(3, 2))
    width = 0.8 / len(models)
    position = np.arange(len(yearly))
    for i, name in enumerate(models):
        offset = (i - (len(models) - 1) / 2) * width
        color = MODEL_COLORS[name]
        top.bar(
            position + offset, yearly[name], width * 0.85, color=color, label=MODEL_LABELS[name]
        )
    expected = yearly["days"] * (1 - settings.backtest.traffic_light_confidence)
    top.scatter(position, expected, marker="_", s=500, color=INK, linewidth=1.2, label="Expected")
    top.set_xticks(position, yearly.index)
    top.set(
        title=f"{level_name(settings.backtest.traffic_light_confidence)} VaR breaches per year",
        ylabel="Breaches",
    )
    top.grid(axis="x", visible=False)
    top.legend(ncols=3, loc="upper right")
    top.margins(y=0.35)
    top.yaxis.set_major_locator(MaxNLocator(integer=True))
    for row, name in enumerate(reversed(models)):
        data = lights[lights["model"] == name]
        for zone, color in ZONE_COLORS.items():
            days = data.loc[data["zone"] == zone, "date"]
            bottom.bar(
                days,
                0.7,
                bottom=row - 0.35,
                width=TIMELINE_DAYS,
                align="edge",
                color=color,
                linewidth=0,
            )
    bottom.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in reversed(models)])
    window = settings.backtest.traffic_light_window
    bottom.set_title(f"Basel traffic light, rolling {window} days")
    bottom.grid(False)
    bottom.set_ylim(-0.6, len(models) + 0.4)
    legend = {
        "green": f"Green: 0 to {settings.backtest.yellow_from - 1} breaches",
        "yellow": f"Yellow: {settings.backtest.yellow_from} to {settings.backtest.red_from - 1}",
        "red": f"Red: {settings.backtest.red_from}+",
    }
    handles = [Patch(color=ZONE_COLORS[z], label=label) for z, label in legend.items()]
    bottom.legend(handles=handles, ncols=3, loc="upper left")
    return figure


def stress(table: pd.DataFrame, portfolio: Portfolio) -> Figure:
    """Loss by asset, one panel per scenario."""
    assets = table.drop(index="Total").iloc[::-1]
    figure, axes = plt.subplots(1, len(table.columns), figsize=WIDE, sharex=True, sharey=True)
    for axis, name in zip(np.atleast_1d(axes), table, strict=True):
        bars = axis.barh([portfolio.names[t] for t in assets.index], assets[name], 0.6)
        for bar, amount in zip(bars, assets[name], strict=True):
            bar.set_color(DIVERGING[2] if amount > 0 else DIVERGING[0])
        labels = [eur_thousands(v) for v in assets[name]]
        axis.bar_label(bars, labels, padding=3, fontsize=8)
        axis.set_title(f"{name}\nTotal loss {eur(table.loc['Total', name])}")
        axis.axvline(0, color=MUTED, linewidth=0.8)
        axis.xaxis.set_major_formatter(THOUSANDS)
        axis.tick_params(axis="x", labelsize=7)
        axis.grid(axis="y", visible=False)
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.margins(x=0.28)
    figure.supxlabel("Loss (red) or gain (blue)", fontsize=8, color=MUTED)
    return figure


def optimization(weights: pd.DataFrame, returns: pd.DataFrame, portfolio: Portfolio) -> Figure:
    """Current target weights and out-of-sample drawdowns."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=TALL)
    position = np.arange(len(weights))
    width = 0.8 / len(weights.columns)
    for i, name in enumerate(weights):
        offset = (i - (len(weights.columns) - 1) / 2) * width
        color, label = STRATEGY_COLORS[name], STRATEGY_LABELS[name]
        bars = top.bar(position + offset, weights[name], width * 0.9, color=color, label=label)
        top.bar_label(bars, [f"{v:.0%}" for v in weights[name]], fontsize=7, padding=1)
        depth = drawdowns(returns[[name]])[name]
        bottom.plot(depth, color=color, linewidth=1.2, label=label)
    top.set_xticks(position, [portfolio.names[t].replace(" ", "\n", 1) for t in weights.index])
    top.set(title="Weights from the latest window", ylabel="Weight")
    top.grid(axis="x", visible=False)
    top.legend(ncols=4, loc="upper right")
    top.margins(y=0.25)
    bottom.set(title="Out-of-sample drawdown, net of costs", ylabel="Drawdown")
    bottom.legend(ncols=4, loc="lower left")
    for axis in (top, bottom):
        axis.yaxis.set_major_formatter(PercentFormatter(1, 0))
    return figure


def _asset_lines(axis: Axes, data: pd.DataFrame, portfolio: Portfolio) -> None:
    colors = asset_colors(portfolio.tickers)
    for ticker in data:
        axis.plot(data[ticker], color=colors[ticker], linewidth=1.1, label=portfolio.names[ticker])
    axis.xaxis.set_major_locator(YearLocator(2))
    axis.xaxis.set_major_formatter(DateFormatter("%Y"))


def _var_es_row(
    summary: pd.DataFrame, model: str, horizon: int, confidence: float
) -> tuple[float, float]:
    match = (
        (summary["model"] == model)
        & (summary["horizon"] == horizon)
        & np.isclose(summary["confidence"], confidence)
    )
    row = summary[match].iloc[0]
    return float(row["var"]), float(row["es"])

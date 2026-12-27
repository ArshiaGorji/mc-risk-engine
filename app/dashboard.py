"""Streamlit dashboard for the risk engine."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from mcrisk import pipeline
from mcrisk.backtest.engine import BacktestResult, run_backtest
from mcrisk.backtest.summary import coverage_table, traffic_light_table
from mcrisk.config import Portfolio, Settings, load_settings
from mcrisk.data.loader import DataError
from mcrisk.data.quality import quality_report
from mcrisk.models import MODEL_LABELS, MODEL_NAMES
from mcrisk.optimize.walk_forward import (
    STRATEGY_LABELS,
    WalkForwardResult,
    current_weights,
    performance_table,
    walk_forward,
)
from mcrisk.pipeline import Market
from mcrisk.reporting import interactive
from mcrisk.reporting.style import eur, level_name, percent
from mcrisk.risk.analysis import RiskAnalysis, analyze_risk
from mcrisk.stress.scenarios import stress_table

CONFIG = Path(__file__).parents[1] / "config" / "portfolio.yaml"
CONFIDENCE_OPTIONS = (0.95, 0.975, 0.99, 0.995)
HORIZON_OPTIONS = (1, 5, 10, 20)
SIMULATION_OPTIONS = (10_000, 50_000, 100_000, 250_000)
LOOKBACK_OPTIONS = (250, 500, 1000)
COLUMNS = ["ticker", "name", "weight", "group", "duration"]
CACHE_SECONDS = 3600


# Settings travel as JSON so that Streamlit can use them as cache keys.
@st.cache_data(show_spinner="Loading prices ...", ttl=CACHE_SECONDS)
def cached_market(settings_json: str) -> Market:
    """Load prices."""
    return pipeline.load_market(Settings.model_validate_json(settings_json))


@st.cache_data(show_spinner="Simulating losses ...", max_entries=10)
def cached_risk(settings_json: str) -> RiskAnalysis:
    """Run all risk models."""
    settings = Settings.model_validate_json(settings_json)
    return analyze_risk(cached_market(settings_json).returns, settings)


@st.cache_data(show_spinner="Running the backtest ...", max_entries=5)
def cached_backtest(settings_json: str, model: str) -> BacktestResult:
    """Backtest one model."""
    settings = Settings.model_validate_json(settings_json)
    return run_backtest(cached_market(settings_json).returns, settings, (model,))


@st.cache_data(show_spinner="Optimizing ...", max_entries=5)
def cached_optimization(settings_json: str) -> tuple[pd.DataFrame, WalkForwardResult]:
    """Optimize weights and run the walk-forward test."""
    settings = Settings.model_validate_json(settings_json)
    returns = cached_market(settings_json).returns
    return current_weights(returns, settings), walk_forward(returns, settings)


@st.cache_data(show_spinner="Building the report (about 1-2 minutes) ...", max_entries=3)
def cached_report(settings_json: str) -> bytes:
    """Run the full pipeline in a temporary folder and return the PDF."""
    settings = Settings.model_validate_json(settings_json)
    with tempfile.TemporaryDirectory() as folder:
        reporting = settings.reporting.model_copy(update={"output_dir": Path(folder)})
        settings = settings.model_copy(update={"reporting": reporting})
        return pipeline.run_all(settings, refresh=False).read_bytes()


def read_upload(file: IO[bytes]) -> pd.DataFrame:
    """Read positions from CSV or Excel."""
    is_csv = file.name.lower().endswith(".csv")
    table = pd.read_csv(file) if is_csv else pd.read_excel(file)
    table.columns = table.columns.astype(str).str.strip().str.lower()
    missing = {"ticker", "weight", "group"} - set(table.columns)
    if missing:
        raise ValueError(f"upload needs the columns: {', '.join(sorted(missing))}")
    if "name" not in table:
        table["name"] = table["ticker"]
    return table.reindex(columns=COLUMNS)


def build_portfolio(table: pd.DataFrame, value: float) -> Portfolio:
    """Validate the edited positions."""
    rows = table.dropna(subset=["ticker"]).astype(object)
    rows = rows.where(rows.notna(), None)
    return Portfolio(value=value, assets=rows.to_dict("records"))


def sidebar(base: Settings) -> tuple[Settings, str, float, int]:
    """Collect the inputs and return validated settings, model, confidence and horizon."""
    side = st.sidebar
    side.header("Inputs")
    upload = side.file_uploader("Positions (CSV or Excel)", type=["csv", "xlsx"])
    default = pd.DataFrame([a.model_dump() for a in base.portfolio.assets])[COLUMNS]
    positions = side.data_editor(
        read_upload(upload) if upload else default,
        num_rows="dynamic",
        hide_index=True,
        column_order=["ticker", "weight", "group", "duration", "name"],
        key=f"positions_{upload.file_id if upload else 'default'}",
        column_config={
            "weight": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "group": st.column_config.SelectboxColumn(options=["equity", "bond", "gold"]),
            "duration": st.column_config.NumberColumn(min_value=0.0),
        },
    )
    side.caption(f"Sum of weights: {positions['weight'].sum():.3f}. All tickers must be in EUR.")
    value = side.number_input(
        "Portfolio value (EUR)", min_value=1_000.0, value=base.portfolio.value, step=100_000.0
    )
    confidence = side.selectbox("Confidence", CONFIDENCE_OPTIONS, 2, format_func=level_name)
    horizon = side.selectbox("Horizon (days)", HORIZON_OPTIONS)
    simulations = side.selectbox("Simulations", SIMULATION_OPTIONS, 2, format_func="{:,}".format)
    lookback = side.selectbox("Lookback (days)", LOOKBACK_OPTIONS, 1)
    model = side.selectbox("Model", MODEL_NAMES, 4, format_func=MODEL_LABELS.get)
    risk = base.risk.model_dump() | {
        "confidence": sorted({*base.risk.confidence, confidence}),
        "horizons": sorted({*base.risk.horizons, horizon}),
        "simulations": simulations,
        "lookback": lookback,
    }
    changes = {"portfolio": build_portfolio(positions, value).model_dump(), "risk": risk}
    return Settings(**(base.model_dump() | changes)), model, confidence, horizon


def select(table: pd.DataFrame, confidence: float, horizon: int | None = None) -> pd.DataFrame:
    """Filter a result table."""
    rows = table[np.isclose(table["confidence"], confidence)]
    return rows if horizon is None else rows[rows["horizon"] == horizon]


def show_overview(
    settings: Settings, market: Market, risk: RiskAnalysis, model: str, level: float, horizon: int
) -> None:
    """Key figures and portfolio history."""
    row = select(risk.summary, level, horizon).set_index("model").loc[model]
    limit = risk.limits.set_index("model").loc[model]
    cells = [*st.columns(2), *st.columns(2)]
    cells[0].metric(f"{horizon}-day {level_name(level)} VaR", eur(row["var"]))
    cells[1].metric(f"{horizon}-day {level_name(level)} ES", eur(row["es"]))
    cells[2].metric("Limit utilization", percent(limit["utilization"]))
    cells[3].metric("Limit status", limit["status"].upper())
    st.caption(f"Model: {MODEL_LABELS[model]}. Prices up to {market.prices.index[-1]:%Y-%m-%d}.")
    portfolio = settings.portfolio
    total = market.returns @ portfolio.weights
    growth = market.prices / market.prices.iloc[0] * 100
    wealth = 100 * (1 + total).cumprod()
    st.plotly_chart(interactive.asset_lines(growth, wealth, portfolio, "Growth of €100", ",.0f"))
    window = settings.reporting.volatility_window
    scale = np.sqrt(settings.reporting.trading_days)
    volatility = market.returns.rolling(window).std() * scale
    title = f"Rolling {window}-day volatility, annualized"
    total_volatility = total.rolling(window).std() * scale
    st.plotly_chart(interactive.asset_lines(volatility, total_volatility, portfolio, title, ".0%"))


def show_risk(
    settings: Settings, risk: RiskAnalysis, model: str, level: float, horizon: int
) -> None:
    """Loss distribution, model comparison and contributions."""
    summary = select(risk.summary, level, horizon)
    st.plotly_chart(interactive.model_bars(summary))
    one_day = select(risk.summary, level, 1).set_index("model").loc[model]
    losses = risk.losses.loc[risk.losses["model"] == model, "loss"]
    title = f"{MODEL_LABELS[model]}: 1-day losses, {level_name(level)}"
    st.plotly_chart(interactive.loss_histogram(losses, one_day["var"], one_day["es"], title))
    st.plotly_chart(interactive.share_bars(risk.contributions, settings.portfolio))
    st.subheader("All results")
    table = risk.summary.assign(model=risk.summary["model"].map(MODEL_LABELS))
    money = dict.fromkeys(["var", "es", "var_se", "es_se"], "€{:,.0f}")
    formats = money | {"confidence": level_name}
    st.dataframe(table.style.format(formats, na_rep="-"), hide_index=True)
    st.subheader("Limit check")
    limits = risk.limits.assign(model=risk.limits["model"].map(MODEL_LABELS))
    shares = dict.fromkeys(["var_share", "limit", "utilization"], "{:.1%}")
    st.dataframe(limits.style.format(shares | {"var": "€{:,.0f}"}), hide_index=True)


def show_backtest(settings: Settings, settings_json: str, model: str, level: float) -> None:
    """Backtest of the selected model, started by button."""
    st.write(f"Rolling 1-day forecasts with **{MODEL_LABELS[model]}**.")
    key = (settings_json, model)
    if st.button("Run backtest"):
        st.session_state["backtest"] = key
    if st.session_state.get("backtest") != key:
        st.info("Press the button to run the backtest for the current inputs.")
        return
    result = cached_backtest(settings_json, model)
    forecasts = select(result.forecasts, level)
    st.plotly_chart(interactive.pnl_against_var(forecasts, settings.portfolio.value))
    zone = traffic_light_table(result.forecasts, settings).iloc[-1]
    window = settings.backtest.traffic_light_window
    st.metric(
        f"Basel zone, last {window} days",
        zone["zone"].upper(),
        f"{zone['breaches']} breaches",
        delta_color="off",
    )
    table = coverage_table(result).drop(columns=["model", "mean_var", "mean_es"])
    st.dataframe(table.style.format(precision=3), hide_index=True)
    st.caption("P-values below 0.05 reject the model. The 20-day VaR is not backtested.")


def show_stress(settings: Settings, market: Market) -> None:
    """Stress losses."""
    table = stress_table(market.prices, settings)
    scenario = st.selectbox("Scenario", table.columns)
    st.plotly_chart(interactive.stress_bars(table, settings.portfolio, scenario))
    named = table.rename(index=settings.portfolio.names)
    st.dataframe(named.style.format("€{:,.0f}"))


def show_optimization(settings: Settings, settings_json: str) -> None:
    """Optimized weights and walk-forward test."""
    weights, result = cached_optimization(settings_json)
    st.plotly_chart(interactive.weight_bars(weights, settings.portfolio))
    st.plotly_chart(interactive.drawdown_lines(result.returns))
    table = performance_table(result, settings).rename(index=STRATEGY_LABELS)
    st.dataframe(table.style.format("{:.2%}"))


def show_quality(settings: Settings, market: Market) -> None:
    """Data checks."""
    st.dataframe(quality_report(market.raw, settings.data.max_fill_days))
    gaps = pipeline.gap_table(market.raw)
    if len(gaps):
        st.write("Trading days absent from the daily price feed")
        st.dataframe(gaps, hide_index=True)
    window = market.returns.iloc[-settings.risk.lookback :]
    st.plotly_chart(interactive.correlation_heatmap(window.corr(), settings.portfolio))


def show_report_download(settings_json: str) -> None:
    """Build the PDF for the current inputs on request."""
    side = st.sidebar
    side.divider()
    if side.button("Build PDF report"):
        st.session_state["report"] = settings_json
    if st.session_state.get("report") == settings_json:
        pdf = cached_report(settings_json)
        side.download_button("Download PDF report", pdf, "risk_report.pdf", "application/pdf")


def error_text(error: Exception) -> str:
    """Short message without pydantic details."""
    if isinstance(error, ValidationError):
        return "; ".join(e["msg"].removeprefix("Value error, ") for e in error.errors())
    return str(error)


def main() -> None:
    """Draw the page."""
    st.set_page_config("Market Risk Engine", layout="wide")
    st.title("Market Risk Engine")
    st.caption("Educational model portfolio. Not investment advice.")
    try:
        settings, model, level, horizon = sidebar(load_settings(CONFIG))
        settings_json = settings.model_dump_json()
        market = cached_market(settings_json)
        risk = cached_risk(settings_json)
        names = ["Overview", "Risk", "Backtest", "Stress", "Optimization", "Data Quality"]
        overview, risk_tab, backtest, stress, optimization, quality = st.tabs(names)
        with overview:
            show_overview(settings, market, risk, model, level, horizon)
        with risk_tab:
            show_risk(settings, risk, model, level, horizon)
        with backtest:
            show_backtest(settings, settings_json, model, level)
        with stress:
            show_stress(settings, market)
        with optimization:
            show_optimization(settings, settings_json)
        with quality:
            show_quality(settings, market)
        show_report_download(settings_json)
    except (DataError, ValueError, RuntimeError) as error:
        st.error(f"Please check the inputs: {error_text(error)}")


main()

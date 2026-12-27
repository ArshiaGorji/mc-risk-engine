"""Command line interface."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from mcrisk import pipeline
from mcrisk.config import DEFAULT_CONFIG, Settings, load_settings
from mcrisk.data.loader import DataError

app = typer.Typer(help="Monte Carlo market risk engine.", no_args_is_help=True)
Config = Annotated[Path, typer.Option("--config", "-c", help="YAML configuration file.")]


def _run(stage: Callable[[Settings], object], config: Path) -> None:
    """Load the settings, run one stage and turn known errors into exit code 1."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("yfinance", "matplotlib", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    try:
        stage(load_settings(config))
    except (DataError, FileNotFoundError, ValueError, RuntimeError) as error:
        logging.getLogger("mcrisk").error("%s", error)
        raise typer.Exit(1) from error


@app.command()
def data(config: Config = DEFAULT_CONFIG) -> None:
    """Download prices and check their quality."""
    _run(pipeline.run_data, config)


@app.command()
def risk(config: Config = DEFAULT_CONFIG) -> None:
    """Calculate VaR, ES, contributions and limits."""
    _run(pipeline.run_risk, config)


@app.command()
def backtest(config: Config = DEFAULT_CONFIG) -> None:
    """Backtest all models."""
    _run(pipeline.run_backtests, config)


@app.command()
def stress(config: Config = DEFAULT_CONFIG) -> None:
    """Run the stress scenarios."""
    _run(pipeline.run_stress, config)


@app.command()
def optimize(config: Config = DEFAULT_CONFIG) -> None:
    """Optimize weights and test them out of sample."""
    _run(pipeline.run_optimize, config)


@app.command()
def report(config: Config = DEFAULT_CONFIG) -> None:
    """Build the PDF report from saved results."""
    _run(pipeline.run_report, config)


@app.command("all")
def run_all(config: Config = DEFAULT_CONFIG) -> None:
    """Run every step with fresh data."""
    _run(pipeline.run_all, config)


if __name__ == "__main__":
    app()

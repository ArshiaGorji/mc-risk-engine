"""Result tables of the backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mcrisk.backtest.engine import BacktestResult, run_backtest
from mcrisk.backtest.scores import diebold_mariano, fz0_score, quantile_loss
from mcrisk.backtest.tests import (
    acerbi_szekely_z2,
    christoffersen_independence,
    conditional_coverage,
    kupiec,
    traffic_light,
)
from mcrisk.config import Settings

BENCHMARK = "historical"
# Each step adds one feature: fat tails, then time-varying volatility.
INCREMENTAL_PAIRS = (("mc_student", "mc_normal"), ("garch_copula", "mc_student"))
SENSITIVITY_MODELS = ("historical", "parametric", "mc_normal", "mc_student")
SCORES = ("quantile_loss", "fz0")


def add_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Add breach flags and daily scores."""
    loss, var, es = (forecasts[c].to_numpy() for c in ("loss", "var", "es"))
    level = forecasts["confidence"].to_numpy()
    return forecasts.assign(
        breach=loss > var,
        quantile_loss=quantile_loss(loss, var, level),
        fz0=fz0_score(loss, var, es, level),
    )


def coverage_table(result: BacktestResult) -> pd.DataFrame:
    """VaR and ES tests per model and confidence level."""
    rows = []
    groups = add_scores(result.forecasts).groupby(["model", "confidence"], sort=False)
    for (model, level), group in groups:
        hits = group["breach"].to_numpy()
        z2 = acerbi_szekely_z2(
            group["loss"].to_numpy(),
            group["var"].to_numpy(),
            group["es"].to_numpy(),
            level,
            result.exceedance[model, level],
        )
        rows.append(
            {
                "model": model,
                "confidence": level,
                "days": len(hits),
                "expected": len(hits) * (1 - level),
                "breaches": int(hits.sum()),
                "breach_rate": hits.mean(),
                "kupiec_p": kupiec(int(hits.sum()), len(hits), level).p_value,
                "independence_p": christoffersen_independence(hits).p_value,
                "conditional_p": conditional_coverage(hits, level).p_value,
                "z2": z2.statistic,
                "z2_p": z2.p_value,
                "mean_var": group["var"].mean(),
                "mean_es": group["es"].mean(),
                "quantile_loss": group["quantile_loss"].mean(),
                "fz0": group["fz0"].mean(),
            }
        )
    return pd.DataFrame(rows)


def comparison_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Diebold-Mariano tests against the benchmark and between model steps."""
    models = list(forecasts["model"].unique())
    pairs = [(m, BENCHMARK) for m in models if m != BENCHMARK and BENCHMARK in models]
    pairs += [pair for pair in INCREMENTAL_PAIRS if set(pair) <= set(models)]
    scored = add_scores(forecasts)
    rows = []
    for level, group in scored.groupby("confidence"):
        for score in SCORES:
            table = group.pivot(index="date", columns="model", values=score)
            for model, benchmark in pairs:
                test = diebold_mariano(table[model].to_numpy(), table[benchmark].to_numpy())
                rows.append([level, score, model, benchmark, *test])
    columns = ["confidence", "score", "model", "benchmark", "difference", "statistic", "p_value"]
    return pd.DataFrame(rows, columns=columns)


def breaches_per_year(forecasts: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Breach count per calendar year and model."""
    data = forecasts[np.isclose(forecasts["confidence"], confidence)]
    hits = (data["loss"] > data["var"]).astype(int)
    counts = hits.groupby([data["date"].dt.year.rename("year"), data["model"]]).sum()
    table = counts.unstack("model")[list(data["model"].unique())]
    table["days"] = data.groupby(data["date"].dt.year)["date"].nunique()
    return table


def traffic_light_table(forecasts: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Rolling Basel zone per model and day."""
    level = settings.backtest.traffic_light_confidence
    data = forecasts[np.isclose(forecasts["confidence"], level)]
    tables = []
    for model, group in data.groupby("model", sort=False):
        hits = pd.Series((group["loss"] > group["var"]).to_numpy(), group["date"])
        tables.append(traffic_light(hits, settings.backtest).assign(model=model))
    return pd.concat(tables).reset_index()


def sensitivity_table(returns: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Coverage and scores by lookback on common test dates."""
    lookbacks = settings.backtest.sensitivity_lookbacks
    first_day = max(lookbacks)
    tables = [
        coverage_table(
            run_backtest(returns, settings, SENSITIVITY_MODELS, lookback, first_day)
        ).assign(lookback=lookback)
        for lookback in lookbacks
    ]
    return pd.concat(tables, ignore_index=True)

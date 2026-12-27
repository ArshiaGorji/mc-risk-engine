"""Conclusions derived from result tables, never typed by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mcrisk.models import MODEL_LABELS
from mcrisk.reporting.style import level_name, p_value

FAT_TAILS = ("mc_student", "mc_normal")
VOLATILITY = ("garch_copula", "mc_student")
TESTS = {"kupiec_p": "coverage", "independence_p": "independence", "z2_p": "ES"}


def at_level(table: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Rows of one confidence level, indexed by model."""
    return table[np.isclose(table["confidence"], confidence)].set_index("model")


def best_model(coverage: pd.DataFrame, confidence: float) -> str:
    """Model with the lowest joint VaR/ES score (FZ0)."""
    return str(at_level(coverage, confidence)["fz0"].idxmin())


def step_result(
    comparison: pd.DataFrame, pair: tuple[str, str], significance: float
) -> tuple[str, str]:
    """Verdict (yes, partly, no) and evidence for one added model feature."""
    model, benchmark = pair
    rows = comparison[
        (comparison["score"] == "fz0")
        & (comparison["model"] == model)
        & (comparison["benchmark"] == benchmark)
    ]
    better = (rows["difference"] < 0) & (rows["p_value"] < significance)
    verdict = "yes" if better.all() else "partly" if better.any() else "no"
    evidence = "; ".join(
        f"{level_name(row.confidence)}: FZ0 {row.difference:+.3f}, p {p_value(row.p_value)}"
        for row in rows.itertuples()
    )
    return verdict, evidence


def research_answer(comparison: pd.DataFrame, significance: float) -> list[str]:
    """Answer whether fat tails and time-varying volatility improve the forecasts."""
    phrases = {
        "yes": "significantly improve the joint VaR and ES score at every confidence level",
        "partly": "significantly improve the joint VaR and ES score at some levels only",
        "no": "do not significantly improve the joint VaR and ES score",
    }
    steps = {
        "Fat tails (Student-t instead of normal)": FAT_TAILS,
        "Time-varying volatility and a t-copula (GARCH instead of static Student-t)": VOLATILITY,
    }
    sentences = []
    for label, pair in steps.items():
        verdict, evidence = step_result(comparison, pair, significance)
        sentences.append(f"{label} {phrases[verdict]} ({evidence}).")
    return sentences


def failed_tests(row: pd.Series, significance: float) -> list[str]:
    """Names of the backtests that reject a model."""
    return [name for column, name in TESTS.items() if row[column] < significance]


def rejection_summary(coverage: pd.DataFrame, confidence: float, significance: float) -> list[str]:
    """One sentence per model on rejected backtests."""
    sentences = []
    for model, row in at_level(coverage, confidence).iterrows():
        failed = failed_tests(row, significance)
        outcome = f"rejected on {', '.join(failed)}" if failed else "passes all tests"
        breaches = f"{row['breaches']:.0f} breaches, {row['expected']:.1f} expected"
        sentences.append(f"{MODEL_LABELS[str(model)]}: {outcome} ({breaches}).")
    return sentences


def complexity_verdict(
    coverage: pd.DataFrame, comparison: pd.DataFrame, confidence: float, significance: float
) -> str:
    """Overall answer to the research question."""
    best = best_model(coverage, confidence)
    volatility, _ = step_result(comparison, VOLATILITY, significance)
    failed = failed_tests(at_level(coverage, confidence).loc[best], significance)
    if best == VOLATILITY[0] and volatility == "yes":
        answer = "Yes for forecast accuracy: the most complex model has the best score."
    elif best == VOLATILITY[0]:
        answer = "Only partly: the most complex model has the best score, but not at every level."
    else:
        answer = f"No: {MODEL_LABELS[best]} has the best score."
    if failed:
        answer += (
            f" It is not a complete solution, because {MODEL_LABELS[best]} is still rejected "
            f"at {level_name(confidence)} on: {', '.join(failed)}."
        )
    return answer

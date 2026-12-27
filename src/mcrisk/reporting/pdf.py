"""PDF risk report built from saved results."""

from __future__ import annotations

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from mcrisk.config import Settings
from mcrisk.models import MODEL_LABELS
from mcrisk.optimize.walk_forward import STRATEGY_LABELS
from mcrisk.reporting.findings import (
    at_level,
    best_model,
    complexity_verdict,
    rejection_summary,
    research_answer,
)
from mcrisk.reporting.storage import ResultStore
from mcrisk.reporting.style import (
    AXIS,
    GRID,
    INK,
    MUTED,
    PALETTE,
    eur,
    level_name,
    p_value,
    percent,
)
from mcrisk.risk.convergence import convergence_rate

MARGIN = 18 * mm
WIDTH = A4[0] - 2 * MARGIN
CHART_GAP = 5
TITLE = "Market Risk Report"

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9, leading=12.5, textColor=INK)
BULLET = ParagraphStyle("bullet", BODY, leftIndent=10, bulletIndent=0, spaceAfter=2)
HEADING = ParagraphStyle(
    "heading", BODY, fontName="Helvetica-Bold", fontSize=13, leading=17, spaceBefore=6, spaceAfter=5
)
SUBHEADING = ParagraphStyle(
    "subheading", BODY, fontName="Helvetica-Bold", fontSize=10, spaceBefore=7, spaceAfter=3
)
HEADLINE = ParagraphStyle("title", HEADING, fontSize=20, leading=25, spaceBefore=0)
NOTE = ParagraphStyle("note", BODY, fontSize=7.5, leading=10, textColor=MUTED)
CELL = ParagraphStyle("cell", BODY, fontSize=7.8, leading=9.6)
NUMBER = ParagraphStyle("number", CELL, alignment=TA_RIGHT)
KPI_VALUE = ParagraphStyle("kpi", BODY, fontName="Helvetica-Bold", fontSize=14, leading=18)

METHOD = (
    (
        "historical",
        "Returns of the lookback window. 20 days: bootstrap of {block}-day blocks.",
    ),
    ("parametric", "Closed-form normal VaR and ES. 20 days: square-root-of-time rule."),
    ("mc_normal", "Correlated normal shocks from the Cholesky factor of the covariance matrix."),
    (
        "mc_student",
        "Multivariate Student-t shocks with the same variance; degrees of freedom by maximum "
        "likelihood.",
    ),
    (
        "garch_copula",
        "GARCH(1,1) volatility with Student-t errors per asset, joined by a t-copula. EWMA "
        "replaces fits that fail or are not stationary.",
    ),
)


class _NumberedCanvas(Canvas):
    """Adds 'page x of y' footers."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._pages: list[dict] = []

    def showPage(self) -> None:  # noqa: N802
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        for page in self._pages:
            self.__dict__.update(page)
            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor(MUTED))
            footer = "Educational model portfolio. Not investment advice."
            self.drawString(MARGIN, 10 * mm, footer)
            right = f"Page {self._pageNumber} of {len(self._pages)}"
            self.drawRightString(A4[0] - MARGIN, 10 * mm, right)
            super().showPage()
        super().save()


def build_report(store: ResultStore, settings: Settings) -> None:
    """Write the PDF; all figures come from the saved tables."""
    as_of = store.check_consistent()
    document = SimpleDocTemplate(
        str(store.report),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=TITLE,
        author="mcrisk",
    )
    sections = (_summary, _portfolio, _method, _results, _backtest, _stress, _optimization)
    story: list[Flowable] = []
    for section in sections:
        story += section(store, settings, as_of)
    document.build(story, canvasmaker=_NumberedCanvas)


def _summary(store: ResultStore, settings: Settings, as_of: str) -> list[Flowable]:
    level, horizon = settings.limits.confidence, settings.limits.horizon
    significance = settings.backtest.significance
    coverage = store.load_table("backtest_coverage")
    comparison = store.load_table("backtest_comparison")
    summary = at_level(store.load_table("risk_summary"), level)
    one_day = summary[summary["horizon"] == 1]
    limits = store.load_table("risk_limits").set_index("model")
    stress = store.load_table("stress").loc["Total"]
    best = best_model(coverage, level)
    worst = limits["utilization"].idxmax()
    name = level_name(level)
    kpis = [
        (f"1-day {name} VaR", eur(one_day.loc[best, "var"])),
        (f"1-day {name} ES", eur(one_day.loc[best, "es"])),
        (f"{horizon}-day {name} VaR", eur(limits.loc[best, "var"])),
        ("Worst stress loss", eur(stress.max())),
    ]
    equity = _group_shares(store, settings).get("equity", 0.0)
    equity_capital = sum(a.weight for a in settings.portfolio.assets if a.group == "equity")
    points = [
        f"Limit status: <b>{limits.loc[worst, 'status'].upper()}</b>. The highest "
        f"{horizon}-day {name} VaR is {eur(limits.loc[worst, 'var'])} ({MODEL_LABELS[worst]}), "
        f"which uses {percent(limits.loc[worst, 'utilization'])} of the limit.",
        f"The {name} 1-day VaR ranges from {eur(one_day['var'].min())} "
        f"({MODEL_LABELS[one_day['var'].idxmin()]}) to {eur(one_day['var'].max())} "
        f"({MODEL_LABELS[one_day['var'].idxmax()]}).",
        f"Equities are {percent(equity_capital, 0)} of capital and {percent(equity, 0)} of "
        "normal VaR.",
        f"The largest stress loss is {eur(stress.max())} ({stress.idxmax()}), "
        f"{percent(stress.max() / settings.portfolio.value)} of the fund.",
    ]
    return [
        Paragraph(TITLE, HEADLINE),
        Paragraph(
            f"Multi-asset EUR model fund, {eur(settings.portfolio.value)}. Prices up to {as_of}. "
            f"The boxes use {MODEL_LABELS[best]}, the model with the best backtest score.",
            BODY,
        ),
        Spacer(1, 8),
        _kpi_row(kpis),
        Paragraph("Key results", SUBHEADING),
        *_bullets(points),
        Paragraph("Do fat tails and time-varying volatility justify the complexity?", SUBHEADING),
        Paragraph(complexity_verdict(coverage, comparison, level, significance), BODY),
        Spacer(1, 4),
        *_bullets(research_answer(comparison, significance)),
        Paragraph(
            "A lower FZ0 score is better. The p-values come from Diebold-Mariano tests.", NOTE
        ),
        Paragraph(f"Backtest results at {name}", SUBHEADING),
        *_bullets(rejection_summary(coverage, level, significance)),
        PageBreak(),
    ]


def _portfolio(store: ResultStore, settings: Settings, _as_of: str) -> list[Flowable]:
    quality = store.load_table("data_quality")
    gaps = store.load_table("market_gaps")
    rows = [
        [
            a.ticker,
            a.name,
            percent(a.weight, 0),
            eur(a.weight * settings.portfolio.value),
            f"{a.duration:.1f}" if a.duration is not None else "-",
        ]
        for a in settings.portfolio.assets
    ]
    checks = [
        [
            t,
            row.first_date,
            row.last_date,
            f"{row.observations:,}",
            row.missing_days,
            row.zero_return_days,
            row.largest_moves,
        ]
        for t, row in quality.iterrows()
    ]
    gap_text = "".join(
        f" Trading days absent from the daily feed ({status}): {', '.join(days)}."
        for status, days in gaps.astype(str).groupby("status")["date"]
    )
    return [
        Paragraph("1. Portfolio and data", HEADING),
        Paragraph(
            "The weights are a fixed model allocation set by investment policy. All funds are "
            "priced in EUR, so there is no currency conversion.",
            BODY,
        ),
        Spacer(1, 4),
        _table(["Ticker", "Asset", "Weight", "Value", "Duration"], rows, [22, 62, 22, 34, 22], 2),
        _chart(store, "01_growth"),
        Paragraph("Data quality", SUBHEADING),
        _table(
            ["Ticker", "First", "Last", "Days", "Missing", "Zero returns", "Largest daily moves"],
            checks,
            [18, 20, 20, 14, 15, 17, 70],
            3,
            text_last=True,
        ),
        Spacer(1, 4),
        Paragraph(
            f"Dividend-adjusted closes from Yahoo Finance since {settings.data.start}. Earlier "
            "data is excluded because dividend records are incomplete for some funds, which "
            f"creates false losses.{gap_text}",
            BODY,
        ),
        PageBreak(),
    ]


def _method(store: ResultStore, settings: Settings, _as_of: str) -> list[Flowable]:
    block = settings.models.block_length
    rows = [[MODEL_LABELS[name], text.format(block=block)] for name, text in METHOD]
    parameters = store.load_table("risk_parameters").set_index("parameter")["value"]
    levels = " and ".join(level_name(c) for c in settings.risk.confidence)
    horizons = " and ".join(str(h) for h in settings.risk.horizons)
    config = settings.backtest
    points = [
        "<b>VaR</b> is the loss quantile. <b>ES</b> is the mean loss at or beyond VaR. Losses are "
        "positive.",
        f"Confidence levels {levels}; horizons {horizons} days; {settings.risk.simulations:,} "
        f"simulations; {settings.risk.lookback}-day lookback; mean return "
        f"{percent(settings.risk.mean_return, 0)}; seed {settings.risk.seed}.",
        "Multi-day losses compound daily portfolio returns with weights reset every day.",
        f"Fitted degrees of freedom: {parameters['dof'].iloc[0]:.1f} (Student-t model) and "
        f"{parameters['copula_dof']:.1f} (t-copula). Lower values mean fatter tails.",
        "The backtest forecasts each day from data up to the previous day. GARCH is refitted "
        f"every {config.refit_days} days, volatility is updated daily, and each forecast uses "
        f"{config.simulations:,} simulations.",
        "VaR tests: Kupiec, Christoffersen and Basel traffic light. ES test: Acerbi-Szekely Z2 "
        "with simulated one-sided p-values. Scores: quantile loss and Fissler-Ziegel FZ0.",
        f"The {settings.limits.horizon}-day VaR is not backtested, because overlapping periods "
        "break the independence assumption of the tests.",
    ]
    return [
        Paragraph("2. Method", HEADING),
        _table(["Model", "How it works"], rows, [42, 132], 2),
        Spacer(1, 6),
        *_bullets(points),
        Paragraph("Current market conditions", SUBHEADING),
        _chart(store, "02_rolling_volatility", 0.92),
        _chart(store, "03_correlation", 0.56),
        PageBreak(),
    ]


def _results(store: ResultStore, settings: Settings, _as_of: str) -> list[Flowable]:
    summary = store.load_table("risk_summary")
    convergence = store.load_table("convergence")
    rows = [
        [
            MODEL_LABELS[r.model],
            r.horizon,
            level_name(r.confidence),
            eur(r.var),
            _error(r.var_se),
            eur(r.es),
            _error(r.es_se),
        ]
        for r in summary.itertuples()
    ]
    rates = ", ".join(
        f"{convergence_rate(data, 'var_rmse'):.2f} ({MODEL_LABELS[name]})"
        for name, data in convergence.groupby("model")
    )
    level = settings.limits.confidence
    benefit = at_level(store.load_table("risk_diversification"), level)
    benefit = benefit[benefit["horizon"] == 1]["benefit"]
    return [
        Paragraph("3. Risk results", HEADING),
        _table(
            ["Model", "Days", "Level", "VaR", "Std. error", "ES", "Std. error"],
            rows,
            [46, 14, 16, 26, 22, 26, 22],
            1,
        ),
        Paragraph("No standard error: exact value or historical window used directly.", NOTE),
        Spacer(1, 4),
        _chart(store, "06_risk_shares", 0.9),
        Paragraph(
            f"Diversification lowers the 1-day {level_name(level)} VaR by "
            f"{percent(benefit.min(), 0)} to {percent(benefit.max(), 0)}, depending on the "
            "model, compared with the sum of the single positions.",
            BODY,
        ),
        PageBreak(),
        _chart(store, "04_loss_distribution", 0.7),
        _chart(store, "05_tail_comparison", 0.66),
        _chart(store, "07_convergence", 0.66),
        Paragraph(
            f"Simulation errors shrink as expected. Log-log slopes are {rates}; theory says -0.50.",
            BODY,
        ),
        PageBreak(),
    ]


def _backtest(store: ResultStore, settings: Settings, _as_of: str) -> list[Flowable]:
    coverage = store.load_table("backtest_coverage")
    comparison = store.load_table("backtest_comparison")
    sensitivity = store.load_table("backtest_sensitivity")
    level = settings.limits.confidence
    rows = [
        [
            MODEL_LABELS[r.model],
            level_name(r.confidence),
            f"{r.breaches} / {r.expected:.1f}",
            p_value(r.kupiec_p),
            p_value(r.independence_p),
            p_value(r.conditional_p),
            f"{r.z2:.2f}",
            p_value(r.z2_p),
            f"{r.fz0:.3f}",
        ]
        for r in coverage.itertuples()
    ]
    tests = [
        [
            MODEL_LABELS[r.model],
            MODEL_LABELS[r.benchmark],
            level_name(r.confidence),
            f"{r.difference:+.3f}",
            f"{r.statistic:.2f}",
            p_value(r.p_value),
        ]
        for r in comparison[comparison["score"] == "fz0"].itertuples()
    ]
    selected = sensitivity[sensitivity["confidence"].round(6) == round(level, 6)]
    breaches = selected.pivot(index="model", columns="lookback", values="breaches")
    scores = selected.pivot(index="model", columns="lookback", values="fz0")
    lookbacks = list(breaches.columns)
    grid = [
        [
            MODEL_LABELS[m],
            *[f"{breaches.loc[m, n]:.0f}" for n in lookbacks],
            *[f"{scores.loc[m, n]:.3f}" for n in lookbacks],
        ]
        for m in selected["model"].unique()
    ]
    headers = [f"Breaches {n}d" for n in lookbacks] + [f"FZ0 {n}d" for n in lookbacks]
    fits = len(range(0, int(coverage["days"].iloc[0]), settings.backtest.refit_days))
    fits *= len(settings.portfolio.assets)
    fallbacks = len(store.load_table("backtest_fallbacks"))
    share = [132 / len(headers)] * len(headers)
    return [
        Paragraph("4. Backtest", HEADING),
        Paragraph(
            f"{coverage['days'].iloc[0]:,} daily forecasts per model on identical dates. P-values "
            f"below {settings.backtest.significance:g} reject the model. A negative Z2 means "
            f"that ES was too low. EWMA replaced {fallbacks} of {fits} GARCH fits.",
            BODY,
        ),
        Spacer(1, 4),
        _table(
            [
                "Model",
                "Level",
                "Breaches / expected",
                "Kupiec p",
                "Indep. p",
                "Cond. p",
                "Z2",
                "Z2 p",
                "FZ0",
            ],
            rows,
            [42, 14, 28, 16, 16, 16, 13, 14, 15],
            1,
        ),
        _chart(store, "08_pnl_var", 0.84),
        Paragraph("Diebold-Mariano tests on the FZ0 score (negative = model better)", SUBHEADING),
        _table(
            ["Model", "Compared with", "Level", "Difference", "Statistic", "p"],
            tests,
            [48, 48, 18, 22, 20, 16],
            2,
        ),
        PageBreak(),
        _chart(store, "09_breaches", 0.85),
        KeepTogether(
            [
                Paragraph(
                    f"Lookback sensitivity at {level_name(level)}, "
                    f"{selected['days'].iloc[0]:,} common days "
                    f"({selected['expected'].iloc[0]:.1f} breaches expected)",
                    SUBHEADING,
                ),
                _table(["Model", *headers], grid, [42, *share], 1),
            ]
        ),
    ]


def _stress(store: ResultStore, settings: Settings, _as_of: str) -> list[Flowable]:
    table = store.load_table("stress")
    limits = store.load_table("risk_limits")
    names = settings.portfolio.names
    rows = [[names.get(t, t), *[eur(v) for v in row]] for t, row in table.iterrows()]
    checks = [
        [
            MODEL_LABELS[r.model],
            eur(r.var),
            percent(r.var_share),
            percent(r.limit, 0),
            percent(r.utilization),
            r.status.upper(),
        ]
        for r in limits.itertuples()
    ]
    shock = settings.stress.hypothetical
    windows = "; ".join(f"{s.name}: {s.start} to {s.end}" for s in settings.stress.historical)
    config = settings.limits
    return [
        Paragraph("5. Stress tests and limit", HEADING),
        _table(
            ["Loss by asset", *table.columns], rows, [54, *[40] * len(table.columns)], 1, total=True
        ),
        _chart(store, "10_stress", 0.72),
        Paragraph(
            f"Historical replays apply buy-and-hold returns to today's weights ({windows}). The "
            f"hypothetical scenario assumes equities {percent(shock.equity_return, 0)}, rates "
            f"{shock.rate_shift * 1e4:+.0f} bp and gold {percent(shock.gold_return, 0)}; bond "
            "losses use duration only. The 2008 crisis is excluded because the data starts later.",
            BODY,
        ),
        Paragraph(
            f"Limit: {config.horizon}-day {level_name(config.confidence)} VaR below "
            f"{percent(config.max_var, 0)} of fund value (UCITS absolute VaR approach)",
            SUBHEADING,
        ),
        _table(
            ["Model", "VaR", "Share of fund", "Limit", "Utilization", "Status"],
            checks,
            [50, 30, 28, 20, 26, 20],
            1,
        ),
        Paragraph(f"Warning level: {percent(config.warning, 0)} of the limit.", NOTE),
    ]


def _optimization(store: ResultStore, settings: Settings, _as_of: str) -> list[Flowable]:
    table = store.load_table("optimize_performance")
    config = settings.optimize
    rows = [
        [
            STRATEGY_LABELS[name],
            percent(r.annual_return),
            percent(r.annual_volatility),
            percent(r.daily_es, 2),
            percent(r.max_drawdown),
            percent(r.annual_turnover, 0),
        ]
        for name, r in table.iterrows()
    ]
    limitations = [
        "The backtest covers one portfolio and one market history. Few 99% breaches occur, so the "
        "tests have limited power.",
        "Funds stand in for asset classes. Liquidity, fund-specific and intraday risks are not "
        "modelled.",
        "The hypothetical scenario ignores convexity, credit spreads and second-round effects.",
        "The 20-day figures rely on the models and are not backtested.",
        "Funds trade in Frankfurt until 17:30, so US market moves partly appear one day later.",
        "Yahoo Finance is a free source without guarantee; see the data quality table for gaps.",
    ]
    return [
        Paragraph("6. Alternative allocations", HEADING),
        Paragraph(
            f"Out-of-sample test with a {config.window}-day window, quarterly rebalancing, "
            f"{config.cost_bps:g} bp costs, long-only and at most {percent(config.max_weight, 0)} "
            "per asset. The policy weights are shown for comparison and are not changed.",
            BODY,
        ),
        Spacer(1, 4),
        _table(
            [
                "Strategy",
                "Return p.a.",
                "Volatility p.a.",
                f"1-day {level_name(config.confidence)} ES",
                "Max. drawdown",
                "Turnover p.a.",
            ],
            rows,
            [44, 26, 28, 28, 26, 24],
            1,
        ),
        Paragraph(
            "Turnover is the traded value (buys plus sells) relative to the portfolio.", NOTE
        ),
        _chart(store, "11_optimization", 0.78),
        Paragraph("7. Limitations", HEADING),
        *_bullets(limitations),
    ]


def _group_shares(store: ResultStore, settings: Settings) -> pd.Series:
    table = store.load_table("risk_contributions")
    normal = table[table["measure"] == "component_var"].set_index("ticker")["share"]
    return normal.groupby(settings.portfolio.groups).sum()


def _error(value: float) -> str:
    return "-" if pd.isna(value) else f"± {eur(value)}"


def _bullets(items: list[str]) -> list[Flowable]:
    return [Paragraph(text, BULLET, bulletText="•") for text in items]


def _chart(store: ResultStore, name: str, scale: float = 1.0) -> Image:
    path = str(store.chart(name))
    width, height = ImageReader(path).getSize()
    image = Image(path, WIDTH * scale, WIDTH * scale * height / width)
    image.spaceBefore = image.spaceAfter = CHART_GAP
    return image


def _kpi_row(items: list[tuple[str, str]]) -> Table:
    cells = [[Paragraph(label, NOTE), Paragraph(value, KPI_VALUE)] for label, value in items]
    table = Table([cells], [WIDTH / len(items)] * len(items))
    table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(AXIS)),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor(AXIS)),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _table(
    header: list[str],
    rows: list[list[object]],
    widths: list[float],
    text_columns: int,
    total: bool = False,
    text_last: bool = False,
) -> Table:
    """Table with left-aligned text columns first; widths are in millimetres."""
    last = len(header) - 1

    def cells(row: list[object]) -> list[Paragraph]:
        return [
            Paragraph(str(v), CELL if i < text_columns or (text_last and i == last) else NUMBER)
            for i, v in enumerate(row)
        ]

    bold = [[f"<b>{title}</b>" for title in header]]
    body = [*rows[:-1], [f"<b>{v}</b>" for v in rows[-1]]] if total else rows
    table = Table([cells(r) for r in bold + body], [w * mm for w in widths], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.HexColor(PALETTE[0])),
                ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
                ("TOPPADDING", (0, 0), (-1, -1), 1.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    table.hAlign = "LEFT"
    return table

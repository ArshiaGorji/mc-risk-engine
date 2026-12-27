"""Read and write result tables and charts."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from mcrisk.config import Settings

logger = logging.getLogger(__name__)

STAGES = ("data", "risk", "backtest", "stress", "optimize")
REPORT_NAME = "risk_report.pdf"


class ResultStore:
    """Folder with tables, charts and the report of one run."""

    def __init__(self, settings: Settings) -> None:
        self.root = settings.path(settings.reporting.output_dir)
        self.tables = self.root / "tables"
        self.charts = self.root / "charts"
        self.runs = self.root / "runs"
        self.report = self.root / "report" / REPORT_NAME
        for folder in (self.tables, self.charts, self.runs, self.report.parent):
            folder.mkdir(parents=True, exist_ok=True)
        calculation = settings.model_dump_json(exclude={"root", "reporting"})
        self._config = hashlib.sha256(calculation.encode()).hexdigest()[:12]

    def save_table(self, name: str, table: pd.DataFrame, large: bool = False) -> None:
        """Save as CSV, or parquet for large tables."""
        if large:
            table.to_parquet(self.tables / f"{name}.parquet")
        else:
            table.to_csv(self.tables / f"{name}.csv")

    def load_table(self, name: str) -> pd.DataFrame:
        """Load a saved table."""
        large = self.tables / f"{name}.parquet"
        if large.is_file():
            return pd.read_parquet(large)
        return pd.read_csv(self.tables / f"{name}.csv", index_col=0)

    def save_chart(self, name: str, figure: Figure) -> None:
        """Save as PNG and release the figure."""
        figure.savefig(self.charts / f"{name}.png")
        plt.close(figure)

    def chart(self, name: str) -> Path:
        """Path of a saved chart."""
        return self.charts / f"{name}.png"

    def mark_done(self, stage: str, as_of: pd.Timestamp) -> None:
        """Record which data and settings a stage used."""
        text = json.dumps({"as_of": str(as_of.date()), "config": self._config}, indent=2)
        (self.runs / f"{stage}.json").write_text(text + "\n", encoding="utf-8")
        logger.info("Saved %s results to %s", stage, self.root)

    def check_consistent(self) -> str:
        """Return the common data date; fail if stages are missing or do not match."""
        files = {stage: self.runs / f"{stage}.json" for stage in STAGES}
        missing = [stage for stage, file in files.items() if not file.is_file()]
        if missing:
            raise RuntimeError(f"missing results, run first: mcrisk {' / '.join(missing)}")
        runs = [json.loads(file.read_text(encoding="utf-8")) for file in files.values()]
        dates = {run["as_of"] for run in runs}
        configs = {run["config"] for run in runs}
        if len(dates) > 1 or configs != {self._config}:
            raise RuntimeError("saved results use different data or settings, run: mcrisk all")
        return dates.pop()

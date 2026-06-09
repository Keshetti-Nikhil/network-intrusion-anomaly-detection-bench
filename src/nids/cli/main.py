"""Typer CLI: ``nids info`` and ``nids bench``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.table import Table

from nids.runner import run
from nids.types import DataSpec

app = typer.Typer(add_completion=False, help="Network-intrusion anomaly-detection benchmark.")
console = Console()


@app.command()
def info() -> None:
    spec = DataSpec()
    console.print(f"[bold]Flows:[/bold] {spec.n_flows:,}  attack frac: {spec.attack_frac}")
    console.print(f"Alert budget: top {spec.alert_budget:.1%}  seed: {spec.seed}")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_flows: int = typer.Option(1_400_000),
    seed: int = typer.Option(83117),
) -> None:
    spec = DataSpec(n_flows=n_flows, seed=seed)
    summary = run(out_dir, spec)
    table = Table(
        title=f"Intrusion detection — {summary['n_test']:,} test flows, "
        f"attack rate {cast('float', summary['attack_rate']):.3f}"
    )
    for col in ("detector", "AUROC", "AUPRC", "prec@1%", "rec loud", "rec stealth", "rec novel"):
        table.add_column(col)
    for r in cast("list[dict[str, Any]]", summary["results"]):
        table.add_row(
            r["detector"],
            f"{r['auroc']:.3f}",
            f"{r['auprc']:.3f}",
            f"{r['precision_at_budget']:.3f}",
            f"{r['recall_loud']:.3f}",
            f"{r['recall_stealth']:.3f}",
            f"{r['recall_novel']:.3f}",
        )
    console.print(table)


if __name__ == "__main__":
    app()

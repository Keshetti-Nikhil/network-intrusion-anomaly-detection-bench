"""End-to-end smoke test for the runner."""

from __future__ import annotations

import json
from pathlib import Path

from nids.runner import run
from nids.types import DataSpec


def test_run_writes_summary_and_figures(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs" / "latest"
    run(out, DataSpec(n_flows=60_000))
    assert (out / "summary.json").exists()
    data = json.loads((out / "summary.json").read_text())
    assert len(data["results"]) == 4
    figs = list((tmp_path / "results" / "figures").glob("chart_*.png"))
    assert len(figs) == 6


def test_everyone_catches_loud_nobody_catches_stealth(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.chdir(tmp_path)
    summary = run(tmp_path / "r", DataSpec(n_flows=160_000))
    by = {r["detector"]: r for r in summary["results"]}
    # the loud DoS is caught by the Gaussian-distance detector...
    assert by["mahalanobis"]["recall_loud"] > 0.8
    # ...while stealthy exfiltration slips past it.
    assert by["mahalanobis"]["recall_stealth"] < 0.2
    # and the supervised model is blind to the novel family it never trained on.
    assert by["supervised"]["recall_novel"] < 0.1

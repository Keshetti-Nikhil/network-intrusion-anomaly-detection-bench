"""Six charts for the intrusion-detection arena. Palette 'Signal Amber', unique here."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler

from nids.types import Detector, DetectorResult, Family

_COLORS = ("#1B263B", "#415A77", "#778DA9", "#E0A458", "#C44536", "#6A994E")
_BG, _GRID, _ACCENT = "#F5F1E8", "#D9D2C3", "#C44536"


def _style() -> None:
    matplotlib.rcParams.update(
        {
            "figure.facecolor": _BG,
            "axes.facecolor": _BG,
            "savefig.facecolor": _BG,
            "axes.edgecolor": _GRID,
            "axes.grid": True,
            "grid.color": _GRID,
            "grid.alpha": 0.7,
            "axes.prop_cycle": cycler(color=list(_COLORS)),
            "font.size": 10,
            "axes.titlesize": 13,
        }
    )


def render_all(
    results: list[DetectorResult],
    scored: dict[Detector, np.ndarray],
    attack: np.ndarray,
    family: np.ndarray,
    out: Path,
) -> None:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    names = [r.detector.value for r in results]

    def bars(vals: list[float], title: str, ylabel: str, fname: str, accent: str = "max") -> None:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        b = ax.bar(names, vals, color=_COLORS[: len(names)])
        pick = int(np.argmax(vals)) if accent == "max" else int(np.argmin(vals))
        b[pick].set_color(_ACCENT)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=18, ha="right")
        ax.set(ylabel=ylabel, title=title)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)

    bars([r.auprc for r in results], "AUPRC (attack vs benign)", "AUPRC", "chart_1.png")
    bars(
        [r.precision_at_budget for r in results],
        "Precision at 5% alert budget",
        "precision",
        "chart_2.png",
    )

    # 3. recall by attack visibility, grouped bars per detector.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    width = 0.26
    xs = np.arange(len(names))
    for i, (key, col) in enumerate(
        (("recall_loud", _COLORS[5]), ("recall_stealth", _COLORS[3]), ("recall_novel", _ACCENT))
    ):
        ax.bar(
            xs + (i - 1) * width, [getattr(r, key) for r in results], width, label=key, color=col
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set(ylabel="recall @ budget", title="Recall by attack visibility")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_3.png", dpi=130)
    plt.close(fig)

    # 4. the zero-day gap: known-attack recall vs novel-family recall.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    known = [(r.recall_loud + r.recall_stealth) / 2 for r in results]
    novel = [r.recall_novel for r in results]
    ax.bar(xs - 0.2, known, 0.4, label="known attacks", color=_COLORS[1])
    ax.bar(xs + 0.2, novel, 0.4, label="novel (zero-day)", color=_ACCENT)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set(ylabel="recall @ budget", title="Known vs zero-day recall")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_4.png", dpi=130)
    plt.close(fig)

    # 5. precision-recall curves.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for i, (det, s) in enumerate(scored.items()):
        order = np.argsort(-s, kind="mergesort")
        y = attack[order].astype(float)
        tp = np.cumsum(y)
        fp = np.cumsum(1.0 - y)
        prec = tp / np.maximum(tp + fp, 1.0)
        rec = tp / max(1.0, y.sum())
        ax.plot(rec[::50], prec[::50], color=_COLORS[i], label=det.value)
    ax.set(xlabel="recall", ylabel="precision", title="Precision-recall curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "chart_5.png", dpi=130)
    plt.close(fig)

    # 6. what the unsupervised top alerts actually are (Mahalanobis), by family.
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    s = scored[Detector.MAHALANOBIS]
    k = max(1, int(0.01 * s.size))
    top = np.argsort(-s)[:k]
    fams = family[top]
    labels = [f.name.lower() for f in Family]
    counts = [int((fams == int(f)).sum()) for f in Family]
    ax.bar(labels, counts, color=[_COLORS[1], _COLORS[5], _COLORS[2], _COLORS[3], _ACCENT])
    ax.set(
        ylabel="flows in top 1%",
        title="Mahalanobis top alerts by family (benign = false positives)",
    )
    fig.tight_layout()
    fig.savefig(out / "chart_6.png", dpi=130)
    plt.close(fig)

"""Detection metrics: AUROC, AUPRC, and budget-constrained precision / recall."""

from __future__ import annotations

import numpy as np


def auroc(score: np.ndarray, attack: np.ndarray) -> float:
    """Mann-Whitney AUC with tie-averaged ranks; attacks should score higher."""
    pos = int(attack.sum())
    neg = int((~attack).sum())
    if pos == 0 or neg == 0:
        return 0.5
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    avg = (csum - counts + csum + 1) / 2.0
    ranks = avg[inv]
    u = ranks[attack].sum() - pos * (pos + 1) / 2.0
    return float(u / (pos * neg))


def auprc(score: np.ndarray, attack: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision)."""
    order = np.argsort(-score, kind="mergesort")
    y = attack[order].astype(float)
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    total_pos = float(y.sum())
    if total_pos == 0:
        return 0.0
    precision = tp / np.maximum(tp + fp, 1.0)
    # average precision: sum of precision at each positive, normalized by positives.
    return float((precision * y).sum() / total_pos)


def _alert_mask(score: np.ndarray, budget: float) -> np.ndarray:
    """Top ``budget`` fraction of flows by score are flagged as alerts."""
    k = max(1, round(budget * score.size))
    thresh = np.partition(score, -k)[-k]
    mask: np.ndarray = score >= thresh
    return mask


def precision_at_budget(score: np.ndarray, attack: np.ndarray, budget: float) -> float:
    mask = _alert_mask(score, budget)
    flagged = int(mask.sum())
    if flagged == 0:
        return 0.0
    return float(attack[mask].sum() / flagged)


def recall_family(score: np.ndarray, family: np.ndarray, target: int, budget: float) -> float:
    """Fraction of one attack family captured inside the alert budget."""
    mask = _alert_mask(score, budget)
    is_fam = family == target
    denom = int(is_fam.sum())
    if denom == 0:
        return 0.0
    return float((mask & is_fam).sum() / denom)

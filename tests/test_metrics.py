"""Tests for the detection metrics."""

from __future__ import annotations

import numpy as np

from nids.bench import metrics as M


def test_auroc_perfect_and_random() -> None:
    attack = np.array([False, False, True, True])
    assert M.auroc(np.array([0.1, 0.2, 0.8, 0.9]), attack) == 1.0
    assert abs(M.auroc(np.zeros(4), attack) - 0.5) < 1e-9


def test_auprc_perfect() -> None:
    attack = np.array([False, False, True, True])
    assert M.auprc(np.array([0.1, 0.2, 0.8, 0.9]), attack) == 1.0


def test_auprc_bounds() -> None:
    rng = np.random.default_rng(0)
    attack = rng.random(1000) < 0.05
    score = rng.random(1000)
    ap = M.auprc(score, attack)
    assert 0.0 <= ap <= 1.0


def test_precision_at_budget_all_attacks_on_top() -> None:
    score = np.array([0.9, 0.8, 0.1, 0.2, 0.05])
    attack = np.array([True, True, False, False, False])
    # top 40% (k=2) are both attacks => precision 1.0
    assert M.precision_at_budget(score, attack, 0.4) == 1.0


def test_recall_family_counts_within_budget() -> None:
    score = np.array([0.9, 0.8, 0.7, 0.1, 0.05])
    family = np.array([1, 0, 1, 1, 0])
    # top 40% (k=2) = indices 0,1; family-1 flows are {0,2,3}; only 0 is flagged.
    assert M.recall_family(score, family, target=1, budget=0.4) == 1 / 3

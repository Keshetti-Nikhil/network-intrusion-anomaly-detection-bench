"""Orchestration: generate flows, fit detectors, score the test split, chart."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nids.bench import metrics as M
from nids.data.generate import generate
from nids.models.detectors import HBOS, Mahalanobis, PCARecon, Supervised
from nids.types import DataSpec, Detector, DetectorResult, Family


def run(out_dir: Path, spec: DataSpec) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    flows = generate(spec)
    rng = np.random.default_rng(spec.seed + 1)
    n = flows.n
    perm = rng.permutation(n)
    n_test = int(spec.test_frac * n)
    test_idx, train_idx = perm[:n_test], perm[n_test:]

    xtr, ytr, ftr = flows.x[train_idx], flows.attack[train_idx], flows.family[train_idx]
    xte, yte, fte = flows.x[test_idx], flows.attack[test_idx], flows.family[test_idx]

    benign_tr = xtr[ftr == int(Family.BENIGN)]
    # supervised training excludes the novel BEACON family entirely.
    sup_mask = ftr != int(Family.BEACON)

    scored: dict[Detector, np.ndarray] = {
        Detector.MAHALANOBIS: Mahalanobis().fit(benign_tr).score(xte),
        Detector.HBOS: HBOS().fit(benign_tr).score(xte),
        Detector.PCA_RECON: PCARecon().fit(benign_tr).score(xte),
        Detector.SUPERVISED: Supervised().fit(xtr[sup_mask], ytr[sup_mask]).score(xte),
    }

    b = spec.alert_budget
    results: list[DetectorResult] = []
    for det, s in scored.items():
        results.append(
            DetectorResult(
                detector=det,
                auroc=M.auroc(s, yte),
                auprc=M.auprc(s, yte),
                precision_at_budget=M.precision_at_budget(s, yte, b),
                recall_loud=M.recall_family(s, fte, int(Family.DOS), b),
                recall_stealth=M.recall_family(s, fte, int(Family.EXFIL), b),
                recall_novel=M.recall_family(s, fte, int(Family.BEACON), b),
                supervised=det is Detector.SUPERVISED,
            )
        )

    summary = {
        "spec": spec.model_dump(),
        "n_test": int(n_test),
        "attack_rate": float(yte.mean()),
        "results": [r.model_dump() for r in results],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    from nids.viz.charts import render_all

    render_all(results, scored, yte, fte, Path("results/figures"))
    return summary

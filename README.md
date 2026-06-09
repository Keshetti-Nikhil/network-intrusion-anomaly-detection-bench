# network-intrusion-anomaly-detection-bench

[![CI](https://github.com/Keshetti-Nikhil/network-intrusion-anomaly-detection-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Keshetti-Nikhil/network-intrusion-anomaly-detection-bench/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![mypy strict](https://img.shields.io/badge/mypy-strict-2a6db2.svg)](https://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An intrusion-detection benchmark on **1.4M network flows** (3.5% attacks across four
families) comparing three unsupervised detectors — **Mahalanobis distance**, **HBOS**
(histogram outlier score), **PCA reconstruction** — against a **supervised** logistic
baseline, on AUROC, AUPRC, alert-budget precision, and recall split by attack
*visibility* and *novelty*. All four are implemented from scratch in NumPy. One
attack family (a stealthy C2 **beacon**) is withheld from supervised training to
measure the zero-day gap.

> **Headline finding — detectors catch the loud attacks that don't matter and miss
> the quiet ones that do.** Every usable detector flags the volumetric DoS flood
> perfectly (**recall 1.000**) and essentially nothing catches stealthy
> exfiltration (**≤ 0.04**). And on a **never-before-seen** family, the unsupervised
> Mahalanobis distance catches **22%** while the supervised classifier catches
> **0%** — it learned signatures, not anomaly. The supervised model (AUROC 0.742) is
> beaten outright by a plain Gaussian distance (**0.839**) because real attacks are
> multimodal, and even at a generous 5% alert budget **57% of alerts are benign
> heavy-tail false positives**.

## Results (1.4M flows · 350k test · 3.5% attacks · seed 83117 · 5% alert budget)

| Detector | AUROC | AUPRC | Precision@5% | Recall loud (DoS) | Recall stealth (exfil) | Recall novel (beacon) |
|---|---|---|---|---|---|---|
| **mahalanobis** | **0.839** | **0.649** | 0.435 | 1.000 | 0.012 | **0.218** |
| hbos | 0.838 | 0.612 | 0.411 | 1.000 | 0.036 | 0.000 |
| pca_recon | 0.691 | 0.299 | 0.189 | 0.045 | 0.017 | 0.032 |
| supervised | 0.742 | 0.599 | 0.405 | 1.000 | 0.001 | **0.000** |

*Recall is measured inside a fixed 5%-of-traffic alert budget. "Novel" is the C2
beacon family the supervised model never saw in training.*

## Three uncomfortable facts

1. **Loud ≫ stealth.** DoS is trivially detectable (extreme packet rate) — recall
   1.0 for every Gaussian/histogram detector. Exfiltration is built to look like a
   slightly large, slightly long benign flow, and *nothing* surfaces it (≤ 0.04).
   The attacks that are easy to catch are the ones a firewall already stops.
2. **The zero-day gap is real and one-directional.** The supervised classifier ties
   or beats the unsupervised detectors on the *known* families it trained on, but
   scores **0% recall on the novel beacon** — it memorized the signatures of DoS,
   scan, and exfil and has no concept of "unusual." The unsupervised Mahalanobis,
   which assumes nothing about attack shape, still flags **22%** of the novel family.
3. **A linear classifier can't carve multimodal attacks.** DoS lives at high packet
   rate, scan at high fanout, exfil at high bytes — opposite directions in feature
   space. A single logistic boundary can't enclose all three, so the supervised
   AUROC (0.742) *loses* to a one-line Mahalanobis distance (0.839).

This reproduces the long-standing critique of anomaly-based IDS (Sommer & Paxson,
*Outside the Closed World*, 2010): high AUROC hides the fact that the alert budget
fills with benign heavy-tail traffic and the interesting attacks are exactly the
ones that look normal.

## Architecture

```mermaid
flowchart LR
    G[generate: 6 flow features, 4 attack families] --> S[train/test split]
    S --> B[fit on benign only]
    B --> M1[mahalanobis]
    B --> M2[hbos]
    B --> M3[pca_recon]
    S --> M4[supervised: labels, no beacon]
    M1 & M2 & M3 & M4 --> E[AUROC / AUPRC / precision@budget / recall by family]
    E --> R[runs/latest/summary.json]
    E --> F[results/figures/*.png]
```

## Charts

| | |
|---|---|
| ![auprc](results/figures/chart_1.png) | ![precision](results/figures/chart_2.png) |
| ![recall by visibility](results/figures/chart_3.png) | ![zero-day gap](results/figures/chart_4.png) |
| ![pr curves](results/figures/chart_5.png) | ![top alerts by family](results/figures/chart_6.png) |

## Test pyramid

- `test_data.py` — generator shapes, determinism, attack fraction, all families present, beacon minority, DoS rate separation
- `test_metrics.py` — AUROC (perfect/random), AUPRC (perfect/bounds), precision@budget, recall_family
- `test_detectors.py` — score shapes, loud > benign, stealth < loud, supervised zero-day gap, Mahalanobis beats supervised AUROC
- `test_runner.py` — end-to-end summary + 6 figures, everyone catches loud / nobody catches stealth / supervised blind to novel

18 tests, `mypy --strict` clean, `ruff` clean.

## Quickstart

```bash
make install        # uv sync --extra dev
make bench          # 1.4M flows -> runs/latest/summary.json + results/figures/*.png (~13s)
make test           # 18 tests
nids info           # dataset spec
```

Fully offline and deterministic (seeded NumPy); no sklearn — Mahalanobis, HBOS, the
PCA/SVD reconstruction, and the logistic baseline are all in `src/nids`.

## Report

A deep write-up — the flow model, why stealth hides, the multimodal-attack argument,
and the zero-day generalization gap — is at
[`docs/research_report.pdf`](docs/research_report.pdf).

## License

MIT

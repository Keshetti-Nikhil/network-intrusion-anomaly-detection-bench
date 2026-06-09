---
title: "Catching the Loud, Missing the Quiet: A 1.4M-Flow Intrusion-Detection Arena"
subtitle: "Why a Gaussian distance beats a supervised classifier, and nobody catches the stealthy attack"
author: "Nikhil Keshetti"
date: "2025-05-06"
---

# 1. The premise

Anomaly-based intrusion detection is graded almost universally on AUROC, and on
AUROC it looks great. This benchmark exists to show what AUROC hides. On 1.4M
network flows with a realistic mix of loud and stealthy attacks — and one attack
family withheld to simulate a zero-day — the picture that emerges is the one
practitioners actually live with: detectors fire reliably on the volumetric attacks
that a firewall already blocks, the stealthy attacks that matter slip through
untouched, and the supervised model that wins on paper is blind to anything it has
not seen before.

Four detectors compete: three unsupervised (Mahalanobis distance, a histogram
outlier score, and PCA reconstruction error) fit on benign traffic only, and a
supervised logistic classifier trained on labeled attacks. All four are implemented
from scratch in NumPy; there is no sklearn in the dependency list.

# 2. What the bench models

Each flow has six log-scaled features: duration, bytes, packets, bytes-per-packet,
packet rate, and fanout. Benign traffic is the overwhelming majority and is
deliberately **heavy-tailed** — a few percent of benign flows are bulk transfers
(backups, video) that are large, long, and rare, so they sit far from the benign
centroid while being perfectly legitimate. That tail is the central difficulty: the
most anomalous-*looking* flows are often benign.

Four attack families differ by how visible they are:

- **DoS** — a volumetric flood: extreme packet count and packet rate. Loud.
- **SCAN** — a port scan: many tiny flows with very high fanout. Loud in a different
  feature direction.
- **EXFIL** — stealthy exfiltration: a slightly larger, slightly longer flow that is
  engineered to look benign.
- **BEACON** — a C2 beacon: low-and-slow periodic check-ins. This is the **novel**
  family, withheld from the supervised training set, so the bench can measure
  zero-day generalization.

Attacks are 3.5% of traffic, and `test_data.py` verifies the family mix, the
beacon minority, and that DoS really does sit far from benign in packet rate.

# 3. The detectors

- **Mahalanobis** — distance from the benign Gaussian centroid under the full
  inverse covariance. One line of linear algebra; no attack assumptions.
- **HBOS** — a histogram-based outlier score: per-feature benign densities, summed as
  log inverse density. Fast and fully univariate, so it catches single-feature
  extremes but is blind to multivariate structure.
- **PCA reconstruction** — projects a flow onto the top-3 benign principal components
  and scores the residual; a linear autoencoder in disguise.
- **Supervised** — logistic regression on attack labels, standardized features. It
  trains on benign, DoS, scan, and exfil, and **never sees beacon**.

# 4. Metrics

**AUROC** and **AUPRC** are threshold-free; under a 3.5% base rate, AUPRC is the more
honest summary because it does not flatter a detector for correctly ignoring the 96%
benign majority. The operational metrics fix a **5% alert budget** — a SOC can only
investigate so many flows — and ask: of the flagged 5%, what fraction are real
(**precision@budget**), and what fraction of each attack family did we capture
(**recall by family**)? Splitting recall by family is the whole point: a single
aggregate recall would average the trivially-caught DoS with the never-caught exfil
and tell you nothing.

# 5. Results

| Detector | AUROC | AUPRC | Prec@5% | Rec loud | Rec stealth | Rec novel |
|---|---|---|---|---|---|---|
| mahalanobis | 0.839 | 0.649 | 0.435 | 1.000 | 0.012 | 0.218 |
| hbos | 0.838 | 0.612 | 0.411 | 1.000 | 0.036 | 0.000 |
| pca_recon | 0.691 | 0.299 | 0.189 | 0.045 | 0.017 | 0.032 |
| supervised | 0.742 | 0.599 | 0.405 | 1.000 | 0.001 | 0.000 |

![AUPRC](../../results/figures/chart_1.png){width=49%}
![Precision at 5% budget](../../results/figures/chart_2.png){width=49%}

![Recall by attack visibility](../../results/figures/chart_3.png){width=49%}
![Known vs zero-day recall](../../results/figures/chart_4.png){width=49%}

![Precision-recall curves](../../results/figures/chart_5.png){width=49%}
![Mahalanobis top alerts by family](../../results/figures/chart_6.png){width=49%}

# 6. Loud attacks are free; stealthy attacks are invisible

Every detector except PCA reconstruction catches the DoS flood with **recall 1.000**.
That is not impressive — DoS has the most extreme packet rate in the dataset, and any
density or distance model flags it instantly. The same detectors capture **at most
4%** of the stealthy exfiltration. Exfil was constructed to look like a marginally
large benign flow, and against a heavy-tailed benign distribution that camouflage
works completely: the exfil flows are less anomalous than the benign bulk transfers
sharing the alert budget. The detection you get for free is the detection you didn't
need; the detection you need, you don't get.

# 7. The zero-day gap

The most decisive contrast is the novel beacon family. The supervised classifier was
trained on every family *except* beacon, and it captures **0%** of it inside the
alert budget. This is the definition of signature learning: the logistic boundary
encodes "looks like DoS, scan, or exfil," and a beacon looks like none of those. The
unsupervised Mahalanobis detector, which never trained on any attack at all, still
flags **22%** of the beacon family — because a beacon's low packet rate is mildly
off-centroid, and an anomaly detector flags off-centroid by definition. The lesson is
not that unsupervised detection is good (22% is poor); it is that **supervised
detection generalizes to novel attacks essentially not at all**, and a defense that
relies on it has a blind spot exactly where the next attack will come from.

# 8. Why the classifier loses on AUROC

It is tempting to assume the supervised model should dominate the threshold-free
metrics — it has labels. It does not: AUROC 0.742 versus Mahalanobis' 0.839. The
reason is that "attack" is not a single region of feature space. DoS lives at high
packet rate, scan at high fanout, exfil at high bytes — three different directions,
with benign in the middle. A single linear logistic boundary cannot wrap around all
three minority clusters at once, so it compromises and ranks worse overall than a
detector that simply measures distance from benign in every direction. A tree
ensemble would do better here; the point is that the naive supervised choice, the one
people reach for first, is beaten by one line of covariance algebra.

# 9. The alert-budget reality

Precision at the 5% budget tops out at **0.435** (Mahalanobis): even the best
detector spends more than half its alerts on benign heavy-tail traffic. This is the
operational cost AUROC never shows. A SOC analyst working this detector's queue would
dismiss the majority of alerts as benign bulk transfers, and alert fatigue — not
model AUROC — becomes the binding constraint. Chart 6 makes it concrete: the top 1%
of Mahalanobis scores is a mix of DoS and benign bulk, not a clean attack list.

# 10. Threats to validity

The flows are simulated, so the precise gaps depend on the feature design and the
heavy-tail fraction. What is structural, and matches real IDS evaluations, is the
shape: loud volumetric attacks are easy, camouflaged attacks are hard, supervised
models do not extrapolate to unseen families, and a fixed alert budget against a
heavy-tailed benign background caps precision well below what AUROC implies. The
benchmark is a clean-room reproduction of the Sommer & Paxson critique, not a novel
phenomenon.

# 11. Takeaways

1. **Grade with AUPRC and per-family recall, never AUROC alone.** AUROC 0.84 hides
   0.01 recall on the attack you actually care about.
2. **Stealth defeats anomaly detection by construction.** If an attack is built to
   look benign, a benign-trained detector cannot see it.
3. **Supervised detection has a zero-day blind spot.** 0% recall on the held-out
   family; unsupervised detection at least degrades gracefully.
4. **Reach for distance before a linear classifier.** Multimodal attacks beat a
   single logistic boundary; a Mahalanobis distance won outright here.

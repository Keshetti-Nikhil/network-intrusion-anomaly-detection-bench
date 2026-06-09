"""Four anomaly detectors implemented from scratch in NumPy.

Three are unsupervised and fit on benign-only traffic (the standard semi-supervised
anomaly-detection setup): a flow is scored by how far it sits from the benign model.
The fourth is supervised and trains on attack labels -- but never sees the novel
BEACON family, so the bench can measure how it generalizes to a zero-day.

All four expose ``score`` returning an anomaly score where higher = more suspicious.
"""

from __future__ import annotations

import numpy as np


class Mahalanobis:
    """Distance from the benign Gaussian centroid (full covariance)."""

    supervised = False

    def fit(self, x_benign: np.ndarray) -> Mahalanobis:
        self.mu = x_benign.mean(axis=0)
        cov = np.cov(x_benign, rowvar=False) + 1e-6 * np.eye(x_benign.shape[1])
        self.prec = np.linalg.inv(cov)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        d = x - self.mu
        out: np.ndarray = np.einsum("ij,jk,ik->i", d, self.prec, d)
        return out


class HBOS:
    """Histogram-Based Outlier Score: sum of per-feature log inverse density."""

    supervised = False

    def __init__(self, bins: int = 40) -> None:
        self.bins = bins

    def fit(self, x_benign: np.ndarray) -> HBOS:
        self.edges = []
        self.logdens = []
        for j in range(x_benign.shape[1]):
            lo, hi = np.percentile(x_benign[:, j], [0.1, 99.9])
            edges = np.linspace(lo, hi, self.bins + 1)
            hist, _ = np.histogram(x_benign[:, j], bins=edges, density=True)
            hist = hist + 1e-6
            self.edges.append(edges)
            self.logdens.append(np.log(hist))
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        total = np.zeros(x.shape[0])
        for j in range(x.shape[1]):
            idx = np.clip(
                np.searchsorted(self.edges[j], x[:, j], side="right") - 1, 0, self.bins - 1
            )
            total -= self.logdens[j][idx]  # low density => high score
        return total


class PCARecon:
    """Reconstruction error in the benign principal subspace (a linear autoencoder)."""

    supervised = False

    def __init__(self, n_components: int = 3) -> None:
        self.k = n_components

    def fit(self, x_benign: np.ndarray) -> PCARecon:
        self.mu = x_benign.mean(axis=0)
        self.sd = x_benign.std(axis=0) + 1e-9
        z = (x_benign - self.mu) / self.sd
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        self.components = vt[: self.k]
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        proj = z @ self.components.T @ self.components
        out: np.ndarray = ((z - proj) ** 2).sum(axis=1)
        return out


class Supervised:
    """Logistic regression on attack labels. Never sees the novel BEACON family."""

    supervised = True

    def __init__(self, lr: float = 0.2, iters: int = 400) -> None:
        self.lr, self.iters = lr, iters

    def fit(self, x: np.ndarray, y: np.ndarray) -> Supervised:
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0) + 1e-9
        xb = np.column_stack([np.ones(x.shape[0]), (x - self.mu) / self.sd])
        w = np.zeros(xb.shape[1])
        yf = y.astype(float)
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-(xb @ w)))
            w += self.lr * xb.T @ (yf - p) / xb.shape[0]
        self.w = w
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        xb = np.column_stack([np.ones(x.shape[0]), (x - self.mu) / self.sd])
        out: np.ndarray = 1.0 / (1.0 + np.exp(-(xb @ self.w)))
        return out

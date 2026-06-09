"""Deterministic generator of labeled network flows.

Six log-scaled flow features per connection. Benign traffic is the bulk and is
deliberately heavy-tailed: a few percent of benign flows are 'bulk' transfers
(backups, video) that are large and rare, so they sit far from the benign centroid
even though they are perfectly normal. That heavy tail is the whole problem for
unsupervised detection -- the most anomalous-looking flows are often benign.

Four attack families differ in how visible they are:
- DoS  -- loud volumetric flood: extreme packet rate and packet count.
- SCAN -- port scan: many tiny flows, low bytes-per-packet, high fanout.
- EXFIL -- stealthy exfiltration: slightly elevated bytes over a long duration.
- BEACON -- C2 beacon: low-and-slow periodic flows. This is the NOVEL family,
  withheld from any supervised training set to measure zero-day generalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nids.types import DataSpec, Family


@dataclass
class Flows:
    x: np.ndarray  # [n, 6] raw flow features
    family: np.ndarray  # [n] Family code
    attack: np.ndarray  # [n] bool: family != BENIGN

    @property
    def n(self) -> int:
        return int(self.x.shape[0])


def _benign(rng: np.random.Generator, n: int, bulk_frac: float) -> np.ndarray:
    bulk = rng.random(n) < bulk_frac
    dur = np.where(bulk, rng.normal(6.5, 1.0, n), rng.normal(2.2, 0.9, n))
    pkts = np.where(bulk, rng.normal(7.5, 0.8, n), rng.normal(3.0, 0.9, n))
    bpp = rng.normal(6.2, 0.5, n)  # bytes per packet ~ MTU-ish, stable
    bytes_ = pkts + bpp + rng.normal(0, 0.2, n)
    rate = pkts - dur + rng.normal(0, 0.3, n)
    fan = np.where(bulk, rng.normal(0.5, 0.4, n), rng.normal(1.2, 0.6, n))
    return np.column_stack([dur, bytes_, pkts, bpp, rate, fan])


def _dos(rng: np.random.Generator, n: int) -> np.ndarray:
    dur = rng.normal(3.0, 0.8, n)
    pkts = rng.normal(9.5, 0.6, n)  # extreme packet count
    bpp = rng.normal(4.0, 0.4, n)  # tiny packets
    bytes_ = pkts + bpp + rng.normal(0, 0.2, n)
    rate = rng.normal(8.5, 0.5, n)  # extreme rate -> very anomalous
    fan = rng.normal(0.3, 0.3, n)
    return np.column_stack([dur, bytes_, pkts, bpp, rate, fan])


def _scan(rng: np.random.Generator, n: int) -> np.ndarray:
    dur = rng.normal(0.6, 0.5, n)
    pkts = rng.normal(1.2, 0.5, n)  # tiny flows
    bpp = rng.normal(3.6, 0.3, n)
    bytes_ = pkts + bpp + rng.normal(0, 0.2, n)
    rate = pkts - dur + rng.normal(0, 0.3, n)
    fan = rng.normal(4.5, 0.7, n)  # huge fanout across ports/hosts
    return np.column_stack([dur, bytes_, pkts, bpp, rate, fan])


def _exfil(rng: np.random.Generator, n: int) -> np.ndarray:
    # stealthy: looks like a slightly large, slightly long benign flow.
    dur = rng.normal(4.2, 0.9, n)
    pkts = rng.normal(4.2, 0.8, n)
    bpp = rng.normal(6.6, 0.4, n)  # marginally fatter packets
    bytes_ = pkts + bpp + rng.normal(0, 0.2, n)
    rate = pkts - dur + rng.normal(0, 0.3, n)
    fan = rng.normal(1.0, 0.5, n)
    return np.column_stack([dur, bytes_, pkts, bpp, rate, fan])


def _beacon(rng: np.random.Generator, n: int) -> np.ndarray:
    # low-and-slow periodic check-ins: small, regular, long gaps. Hides in benign.
    dur = rng.normal(1.6, 0.5, n)
    pkts = rng.normal(2.4, 0.5, n)
    bpp = rng.normal(5.9, 0.3, n)
    bytes_ = pkts + bpp + rng.normal(0, 0.15, n)
    rate = rng.normal(0.4, 0.3, n)  # very low rate
    fan = rng.normal(0.8, 0.4, n)
    return np.column_stack([dur, bytes_, pkts, bpp, rate, fan])


def generate(spec: DataSpec) -> Flows:
    rng = np.random.default_rng(spec.seed)
    n = spec.n_flows
    n_attack = int(n * spec.attack_frac)
    n_benign = n - n_attack

    # split attacks across families; BEACON (novel) is a minority of attacks.
    shares = np.array([0.34, 0.24, 0.24, 0.18])  # dos, scan, exfil, beacon
    counts = (shares * n_attack).astype(int)
    counts[0] += n_attack - counts.sum()

    parts = [
        (_benign(rng, n_benign, spec.bulk_benign_frac), Family.BENIGN, n_benign),
        (_dos(rng, counts[0]), Family.DOS, counts[0]),
        (_scan(rng, counts[1]), Family.SCAN, counts[1]),
        (_exfil(rng, counts[2]), Family.EXFIL, counts[2]),
        (_beacon(rng, counts[3]), Family.BEACON, counts[3]),
    ]
    x = np.vstack([p[0] for p in parts])
    family = np.concatenate([np.full(p[2], int(p[1])) for p in parts])

    order = rng.permutation(n)
    x, family = x[order], family[order]
    return Flows(x=x, family=family, attack=family != int(Family.BENIGN))

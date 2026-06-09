"""Tests for the network-flow generator."""

from __future__ import annotations

import numpy as np

from nids.data.generate import generate
from nids.types import DataSpec, Family


def test_shapes() -> None:
    f = generate(DataSpec(n_flows=20_000))
    assert f.x.shape == (20_000, 6)
    assert f.family.shape == (20_000,)
    assert f.attack.dtype == bool


def test_determinism() -> None:
    a = generate(DataSpec(n_flows=10_000, seed=3))
    b = generate(DataSpec(n_flows=10_000, seed=3))
    assert np.allclose(a.x, b.x)
    assert np.array_equal(a.family, b.family)


def test_attack_fraction() -> None:
    f = generate(DataSpec(n_flows=50_000, attack_frac=0.035))
    assert abs(f.attack.mean() - 0.035) < 0.01


def test_all_families_present() -> None:
    f = generate(DataSpec(n_flows=80_000))
    present = set(np.unique(f.family).tolist())
    assert present == {int(x) for x in Family}


def test_beacon_is_minority_of_attacks() -> None:
    f = generate(DataSpec(n_flows=80_000))
    n_beacon = int((f.family == int(Family.BEACON)).sum())
    n_attack = int(f.attack.sum())
    assert 0 < n_beacon < n_attack // 2


def test_dos_is_higher_rate_than_benign() -> None:
    f = generate(DataSpec(n_flows=60_000, seed=1))
    rate = f.x[:, 4]
    assert (
        rate[f.family == int(Family.DOS)].mean() > rate[f.family == int(Family.BENIGN)].mean() + 3
    )

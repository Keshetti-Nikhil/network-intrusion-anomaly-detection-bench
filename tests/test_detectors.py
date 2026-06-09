"""Tests for the detectors and the headline contrasts."""

from __future__ import annotations

from nids.bench import metrics as M
from nids.data.generate import generate
from nids.models.detectors import HBOS, Mahalanobis, PCARecon, Supervised
from nids.types import DataSpec, Family


def _split(n: int = 120_000, seed: int = 7):  # type: ignore[no-untyped-def]
    f = generate(DataSpec(n_flows=n, seed=seed))
    benign = f.x[f.family == int(Family.BENIGN)]
    return f, benign


def test_unsupervised_score_shapes() -> None:
    f, benign = _split()
    for det in (Mahalanobis(), HBOS(), PCARecon()):
        s = det.fit(benign).score(f.x[:1000])
        assert s.shape == (1000,)


def test_loud_attacks_score_above_benign() -> None:
    f, benign = _split()
    s = Mahalanobis().fit(benign).score(f.x)
    dos = s[f.family == int(Family.DOS)].mean()
    ben = s[f.family == int(Family.BENIGN)].mean()
    assert dos > ben


def test_stealth_is_near_benign_for_unsupervised() -> None:
    # exfil/beacon are designed to hide: far less anomalous than the loud DoS.
    f, benign = _split()
    s = Mahalanobis().fit(benign).score(f.x)
    dos = s[f.family == int(Family.DOS)].mean()
    exfil = s[f.family == int(Family.EXFIL)].mean()
    assert exfil < dos


def test_supervised_zero_day_gap() -> None:
    # supervised trained without BEACON catches known loud attacks but not the novel one.
    f, _benign = _split(n=160_000, seed=2)
    sup_mask = f.family != int(Family.BEACON)
    sup = Supervised().fit(f.x[sup_mask], f.attack[sup_mask])
    s = sup.score(f.x)
    rec_loud = M.recall_family(s, f.family, int(Family.DOS), 0.05)
    rec_novel = M.recall_family(s, f.family, int(Family.BEACON), 0.05)
    assert rec_loud > 0.8
    assert rec_novel < rec_loud


def test_mahalanobis_beats_supervised_auroc() -> None:
    # multimodal attacks defeat a linear classifier; a Gaussian distance wins overall.
    f, benign = _split(n=160_000, seed=4)
    sup_mask = f.family != int(Family.BEACON)
    maha = Mahalanobis().fit(benign).score(f.x)
    sup = Supervised().fit(f.x[sup_mask], f.attack[sup_mask]).score(f.x)
    assert M.auroc(maha, f.attack) > M.auroc(sup, f.attack)

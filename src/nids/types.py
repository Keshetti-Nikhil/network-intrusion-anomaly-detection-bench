"""Typed specs and results for the network-intrusion anomaly-detection benchmark."""

from __future__ import annotations

from enum import IntEnum, StrEnum

from pydantic import BaseModel, Field


class Family(IntEnum):
    BENIGN = 0
    DOS = 1  # loud volumetric flood -- looks extremely anomalous
    SCAN = 2  # port scan -- many tiny flows
    EXFIL = 3  # stealthy data exfiltration -- looks almost benign
    BEACON = 4  # C2 beacon -- the NOVEL family, held out from supervised training


FEATURES = (
    "log_duration",
    "log_bytes",
    "log_packets",
    "bytes_per_packet",
    "packet_rate",
    "fanout",
)


class Detector(StrEnum):
    MAHALANOBIS = "mahalanobis"
    HBOS = "hbos"
    PCA_RECON = "pca_recon"
    SUPERVISED = "supervised"


class DataSpec(BaseModel):
    n_flows: int = Field(default=1_400_000, ge=10_000)
    attack_frac: float = Field(default=0.035, ge=0.001, le=0.3)
    bulk_benign_frac: float = Field(default=0.06, ge=0.0, le=0.5)  # heavy-tail benign
    alert_budget: float = Field(default=0.05, ge=0.0001, le=0.2)  # top fraction flagged
    test_frac: float = Field(default=0.25, ge=0.05, le=0.5)
    seed: int = Field(default=83117)


class DetectorResult(BaseModel):
    detector: Detector
    auroc: float
    auprc: float  # area under precision-recall; the metric that matters under imbalance
    precision_at_budget: float  # precision among the top alert_budget fraction
    recall_loud: float  # recall on DoS (loud) attacks
    recall_stealth: float  # recall on exfil (stealthy) attacks
    recall_novel: float  # recall on the held-out BEACON family (zero-day)
    supervised: bool  # whether the detector trained on attack labels

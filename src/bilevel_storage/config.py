"""Configuration dataclasses and YAML serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BatteryConfig:
    """Physical and regularization parameters for the battery QP."""

    alpha: float = 15.0
    beta: float = 1.0
    u_max: float = 0.25
    s_max: float = 1.0
    s0: float = 0.5
    s_ref: float = 0.5


@dataclass
class TrainingConfig:
    """Hyperparameters for MSE warm-start and bilevel fine-tuning."""

    hidden_dim: int = 128
    dropout: float = 0.1
    batch_size: int = 64
    mse_lr: float = 1e-3
    bilevel_lr: float = 3e-4
    weight_decay: float = 1e-4
    mse_max_epochs: int = 120
    mse_patience: int = 15
    bilevel_max_epochs: int = 60
    bilevel_patience: int = 12
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    gammas: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    models: list[str] = field(default_factory=lambda: ["GRU", "DLinear"])


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    market: str = "DE"
    markets: list[str] = field(default_factory=lambda: ["DE"])
    source_market: str = "DE"
    data_dir: str = "data/processed"
    results_dir: str = "results"
    val_start_date: str = "2018-07-01"
    test_start_date: str = "2019-01-01"
    horizon: int = 24
    max_seq_len: int = 168
    seq_lens: dict[str, int] = field(default_factory=dict)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    bat_raw = raw.pop("battery", {})
    trn_raw = raw.pop("training", {})
    battery = BatteryConfig(**bat_raw)
    training = TrainingConfig(**trn_raw)
    return ExperimentConfig(**raw, battery=battery, training=training)

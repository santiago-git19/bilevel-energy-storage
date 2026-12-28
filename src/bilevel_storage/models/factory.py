"""Model registry and parameter counting utilities."""

from __future__ import annotations

import torch.nn as nn

from bilevel_storage.models.modern import CausalPatchTransformer, DLinearForecaster
from bilevel_storage.models.recurrent import (
    GRUAttnForecaster,
    GRUForecaster,
    LSTMForecaster,
    MLPForecaster,
    StackedLSTMForecaster,
)


def build_model(
    arch_name: str,
    seq_len: int,
    n_features: int,
    hidden_dim: int = 128,
    horizon: int = 24,
    dropout: float = 0.1,
) -> nn.Module:
    """Instantiate any supported causal forecasting architecture by name."""
    name = arch_name.lower()
    if name == "mlp":
        return MLPForecaster(seq_len, n_features, hidden_dim, horizon, dropout)
    if name == "gru":
        return GRUForecaster(n_features, hidden_dim, horizon, dropout)
    if name == "lstm":
        return LSTMForecaster(n_features, hidden_dim, horizon, dropout)
    if name in ("stackedlstm", "stacked_lstm"):
        return StackedLSTMForecaster(n_features, hidden_dim, horizon, dropout)
    if name in ("gruattn", "gru_attn"):
        return GRUAttnForecaster(n_features, hidden_dim, horizon, dropout)
    if name == "dlinear":
        return DLinearForecaster(seq_len, n_features, horizon=horizon, dropout=dropout)
    if name in ("causalpatchtransformer", "patchtransformer", "transformer"):
        return CausalPatchTransformer(
            seq_len, n_features, hidden_dim=hidden_dim, horizon=horizon, dropout=dropout
        )
    raise ValueError(f"Unknown architecture: {arch_name}")


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

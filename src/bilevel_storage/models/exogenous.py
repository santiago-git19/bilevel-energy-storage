"""Exogenous future NWP & TSO load-forecast fusion architectures."""

from __future__ import annotations

import torch
import torch.nn as nn

from bilevel_storage.models.factory import build_model


class ExogenousFusionForecaster(nn.Module):
    """Fuses a strictly causal historical forecaster with day-ahead/48h future exogenous predictions."""

    def __init__(
        self,
        arch_name: str,
        seq_len: int,
        n_past_features: int,
        n_fut_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.seq_len = seq_len
        self.horizon = horizon

        self.base_model = build_model(
            arch_name,
            seq_len=seq_len,
            n_features=n_past_features,
            hidden_dim=hidden_dim,
            horizon=horizon,
            dropout=dropout,
        )

        # Compact future-exogenous + base-trajectory temporal refinement block
        in_ch = n_fut_features + 1
        self.fut_conv = nn.Sequential(
            nn.Conv1d(in_ch, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fut_head = nn.Sequential(
            nn.Linear(hidden_dim + n_fut_features + 1, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Zero-initialize outer residual projection so warm/random base predictions stabilize rapidly
        last_linear = self.fut_head[-1]
        if isinstance(last_linear, nn.Linear):
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

    def forward(self, x_past: torch.Tensor, z_fut: torch.Tensor) -> torch.Tensor:
        """Predict H-hour prices from historical window (B, L, Fp) and future NWP/load (B, H, Ff)."""
        p_base: torch.Tensor = self.base_model(x_past)  # (B, H)
        inp = torch.cat([z_fut, p_base.unsqueeze(-1)], dim=-1)  # (B, H, Ff + 1)
        conv_feat = self.fut_conv(inp.transpose(1, 2)).transpose(1, 2)  # (B, H, d)
        delta_p: torch.Tensor = self.fut_head(torch.cat([conv_feat, inp], dim=-1)).squeeze(-1)
        return p_base + delta_p

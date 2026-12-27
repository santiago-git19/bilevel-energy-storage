"""Modern causal time-series baselines: DLinear and CausalPatchTransformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SeriesDecomp(nn.Module):
    """Moving-average trend/seasonal decomposition computed strictly within the lookback window."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, F); replicate boundary values so zero information crosses past index L-1
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, :1, :].expand(-1, pad_left, -1)
        end = x[:, -1:, :].expand(-1, pad_right, -1)
        x_padded = torch.cat([front, x, end], dim=1)
        trend = self.avg(x_padded.transpose(1, 2)).transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend


class DLinearForecaster(nn.Module):
    """DLinear decomposition forecaster enhanced with exogenous covariate projection."""

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        horizon: int = 24,
        kernel_size: int = 25,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        eff_kernel = min(kernel_size, seq_len if seq_len % 2 == 1 else max(3, seq_len - 1))
        self.decomp = SeriesDecomp(kernel_size=eff_kernel)
        self.seasonal_linear = nn.Linear(seq_len, horizon)
        self.trend_linear = nn.Linear(seq_len, horizon)
        self.exo_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(seq_len * max(1, n_features - 1), horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seasonal, trend = self.decomp(x[:, :, :1])
        s_out = self.seasonal_linear(seasonal.squeeze(-1))
        t_out = self.trend_linear(trend.squeeze(-1))
        exo_flat = x[:, :, 1:].reshape(x.shape[0], -1)
        exo_out = self.exo_proj(exo_flat)
        out: torch.Tensor = s_out + t_out + exo_out
        return out


class CausalPatchTransformer(nn.Module):
    """Lightweight strictly causal patched Transformer encoder over historical sequences."""

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
        patch_len: int = 6,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        eff_patch = patch_len if seq_len % patch_len == 0 else (4 if seq_len % 4 == 0 else 1)
        self.patch_len = eff_patch
        self.n_patches = seq_len // eff_patch

        self.patch_embed = nn.Linear(eff_patch * n_features, hidden_dim)
        self.register_buffer("pos_enc", self._build_sinusoidal_pos(max_len=256, d_model=hidden_dim))
        self.in_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=2 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )

    @staticmethod
    def _build_sinusoidal_pos(max_len: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, F = x.shape
        usable_L = self.n_patches * self.patch_len
        patches = x[:, L - usable_L :, :].reshape(B, self.n_patches, self.patch_len * F)
        pos_buf: torch.Tensor = self.pos_enc  # type: ignore[assignment]
        tok = self.patch_embed(patches) + pos_buf[:, : self.n_patches, :]
        tok = self.in_drop(tok)

        causal_mask = torch.triu(
            torch.full((self.n_patches, self.n_patches), float("-inf"), device=x.device),
            diagonal=1,
        )
        enc = self.norm(self.encoder(tok, mask=causal_mask))
        pooled = torch.cat([enc[:, -1, :], enc.mean(dim=1)], dim=-1)
        out: torch.Tensor = self.head(pooled)
        return out

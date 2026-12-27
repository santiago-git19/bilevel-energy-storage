"""Market-conditioning layers: causal RevIN normalization and FiLM zone embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from bilevel_storage.models.modern import SeriesDecomp


class RevIN1d(nn.Module):
    """Reversible Instance Normalization over the price channel within each causal window."""

    def __init__(self, num_features: int = 1, eps: float = 1e-4, affine: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize channel 0:num_features using per-sample mean and std over lookback."""
        target = x[:, :, : self.num_features]
        mu = target.mean(dim=1, keepdim=True).detach()
        var = target.var(dim=1, unbiased=False, keepdim=True).detach()
        stdev = torch.sqrt(var + self.eps)
        normed = (target - mu) / stdev
        if self.affine:
            normed = normed * self.affine_weight + self.affine_bias
        if x.shape[2] > self.num_features:
            x_out = torch.cat([normed, x[:, :, self.num_features :]], dim=-1)
        else:
            x_out = normed
        return x_out, mu, stdev

    def denormalize(self, y: torch.Tensor, mu: torch.Tensor, stdev: torch.Tensor) -> torch.Tensor:
        """Restore horizon predictions (B, H) back to input window location and scale."""
        out = y.unsqueeze(-1)
        if self.affine:
            w = self.affine_weight
            safe_w = torch.where(w >= 0, w.clamp(min=1e-3), w.clamp(max=-1e-3))
            out = (out - self.affine_bias) / safe_w
        out = out * stdev + mu
        return out.squeeze(-1)


class MarketFiLM(nn.Module):
    """Feature-wise Linear Modulation (FiLM) conditioned on discrete bidding-zone ID."""

    def __init__(self, num_markets: int, feature_dim: int, horizon: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(num_markets, feature_dim)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)

        self.proj_gamma = nn.Linear(feature_dim, feature_dim)
        self.proj_beta = nn.Linear(feature_dim, feature_dim)
        self.horizon_bias = nn.Embedding(num_markets, horizon)

        # Initialize FiLM transform at exact identity while preserving embedding gradients
        nn.init.zeros_(self.proj_gamma.weight)
        nn.init.zeros_(self.proj_gamma.bias)
        nn.init.zeros_(self.proj_beta.weight)
        nn.init.zeros_(self.proj_beta.bias)
        nn.init.zeros_(self.horizon_bias.weight)

    def forward(self, h: torch.Tensor, market_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulate latent representation (B, D) and return per-horizon bias (B, H)."""
        e = self.emb(market_id)
        dgamma = self.proj_gamma(e)
        beta = self.proj_beta(e)
        h_mod = (1.0 + dgamma) * h + beta
        bias_h = self.horizon_bias(market_id)
        return h_mod, bias_h


class ConditionedForecaster(nn.Module):
    """Causal forecaster supporting RevIN instance normalization and MarketFiLM conditioning."""

    def __init__(
        self,
        arch_name: str,
        seq_len: int,
        n_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
        use_revin: bool = False,
        num_markets: int = 0,
    ) -> None:
        super().__init__()
        self.arch_name = arch_name.lower()
        self.seq_len = seq_len
        self.horizon = horizon
        self.use_revin = use_revin
        self.num_markets = num_markets
        self.revin = RevIN1d(num_features=1, eps=1e-4, affine=True) if use_revin else None

        if self.arch_name == "gru":
            self.backbone: nn.Module = nn.GRU(n_features, hidden_dim, num_layers=1, batch_first=True)
            latent_dim = hidden_dim
        elif self.arch_name in ("stackedlstm", "stacked_lstm"):
            self.backbone = nn.LSTM(
                n_features,
                hidden_dim,
                num_layers=2,
                batch_first=True,
                dropout=dropout,
            )
            latent_dim = hidden_dim
        elif self.arch_name in ("causalpatchtransformer", "patchtransformer", "transformer"):
            patch_len = 6 if seq_len % 6 == 0 else (4 if seq_len % 4 == 0 else 1)
            self.patch_len = patch_len
            self.n_patches = seq_len // patch_len
            self.patch_embed = nn.Linear(patch_len * n_features, hidden_dim)
            self.register_buffer("pos_enc", self._build_pos(256, hidden_dim))
            self.in_drop = nn.Dropout(dropout)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=2 * hidden_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.backbone = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(hidden_dim)
            latent_dim = 2 * hidden_dim
        elif self.arch_name == "dlinear":
            eff_kernel = min(25, seq_len if seq_len % 2 == 1 else max(3, seq_len - 1))
            self.decomp = SeriesDecomp(kernel_size=eff_kernel)
            self.seasonal_linear = nn.Linear(seq_len, horizon)
            self.trend_linear = nn.Linear(seq_len, horizon)
            self.exo_proj = nn.Linear(seq_len * max(1, n_features - 1), hidden_dim)
            latent_dim = hidden_dim
        else:
            raise ValueError(f"Unsupported architecture for ConditionedForecaster: {arch_name}")

        self.drop = nn.Dropout(dropout)
        if self.arch_name in ("causalpatchtransformer", "patchtransformer", "transformer"):
            self.head: nn.Module = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, horizon),
            )
        else:
            self.head = nn.Linear(latent_dim, horizon)

        self.film = MarketFiLM(num_markets, latent_dim, horizon) if num_markets > 0 else None

    @staticmethod
    def _build_pos(max_len: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x: torch.Tensor, market_id: torch.Tensor | None = None) -> torch.Tensor:
        mu = stdev = None
        if self.revin is not None:
            x, mu, stdev = self.revin.normalize(x)

        bias_h: torch.Tensor | None = None
        if self.arch_name == "dlinear":
            seasonal, trend = self.decomp(x[:, :, :1])
            base = self.seasonal_linear(seasonal.squeeze(-1)) + self.trend_linear(trend.squeeze(-1))
            latent = torch.relu(self.exo_proj(x[:, :, 1:].reshape(x.shape[0], -1)))
            if self.film is not None and market_id is not None:
                latent, bias_h = self.film(latent, market_id)
            out: torch.Tensor = base + self.head(self.drop(latent))
        else:
            if self.arch_name == "gru":
                _, h_last = self.backbone(x)
                latent = h_last[-1]
            elif self.arch_name in ("stackedlstm", "stacked_lstm"):
                _, (h_last, _) = self.backbone(x)
                latent = h_last[-1]
            else:
                B, L, F_in = x.shape
                usable = self.n_patches * self.patch_len
                patches = x[:, L - usable :, :].reshape(B, self.n_patches, self.patch_len * F_in)
                pos_buf: torch.Tensor = self.pos_enc  # type: ignore[assignment]
                tok = self.in_drop(self.patch_embed(patches) + pos_buf[:, : self.n_patches, :])
                mask = torch.triu(
                    torch.full((self.n_patches, self.n_patches), float("-inf"), device=x.device),
                    diagonal=1,
                )
                enc = self.norm(self.backbone(tok, mask=mask))
                latent = torch.cat([enc[:, -1, :], enc.mean(dim=1)], dim=-1)

            if self.film is not None and market_id is not None:
                latent, bias_h = self.film(latent, market_id)
            out = self.head(self.drop(latent))

        if bias_h is not None:
            out = out + bias_h
        if self.revin is not None and mu is not None and stdev is not None:
            out = self.revin.denormalize(out, mu, stdev)
        return out

"""Classical causal baseline and recurrent architectures (MLP, GRU, LSTM, GRUAttn)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPForecaster(nn.Module):
    """Multi-layer perceptron over flattened historical window (seq_len * n_features)."""

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * n_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class GRUForecaster(nn.Module):
    """Single-layer strictly causal GRU projecting final hidden state h_L."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_dim, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_last = self.gru(x)
        out: torch.Tensor = self.head(self.drop(h_last[-1]))
        return out


class LSTMForecaster(nn.Module):
    """Single-layer strictly causal LSTM projecting final hidden state h_L."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_last, _) = self.lstm(x)
        out: torch.Tensor = self.head(self.drop(h_last[-1]))
        return out


class StackedLSTMForecaster(nn.Module):
    """Two-layer strictly causal Stacked LSTM."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_last, _) = self.lstm(x)
        out: torch.Tensor = self.head(self.drop(h_last[-1]))
        return out


class GRUAttnForecaster(nn.Module):
    """Causal GRU with additive Bahdanau temporal attention and learned per-hour queries."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        horizon: int = 24,
        dropout: float = 0.1,
        attn_dim: int | None = None,
    ) -> None:
        super().__init__()
        attn_d = attn_dim if attn_dim is not None else max(32, hidden_dim // 2)
        self.horizon = horizon
        self.gru = nn.GRU(n_features, hidden_dim, num_layers=1, batch_first=True)
        self.queries = nn.Parameter(torch.randn(horizon, hidden_dim) * 0.02)
        self.W_h = nn.Linear(hidden_dim, attn_d, bias=False)
        self.W_q = nn.Linear(hidden_dim, attn_d, bias=True)
        self.v_a = nn.Linear(attn_d, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        H, h_last = self.gru(x)  # (B, L, h), (1, B, h)
        Wh = self.W_h(H).unsqueeze(1)  # (B, 1, L, attn_d)
        Wq = self.W_q(self.queries).unsqueeze(0).unsqueeze(2)  # (1, H_out, 1, attn_d)
        scores = self.v_a(torch.tanh(Wh + Wq)).squeeze(-1)  # (B, H_out, L)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.bmm(attn, H)  # (B, H_out, h)
        h_last_exp = h_last[-1].unsqueeze(1).expand(-1, self.horizon, -1)
        comb = self.drop(torch.cat([ctx, h_last_exp], dim=-1))
        out: torch.Tensor = self.head(comb).squeeze(-1)
        if return_attn:
            return out, attn
        return out

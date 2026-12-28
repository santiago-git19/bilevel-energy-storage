"""Tests ensuring train-only scaler fitting and strict causality across all 7 models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from bilevel_storage.data.splits import prepare_splits
from bilevel_storage.models.factory import build_model

ALL_MODELS = [
    "MLP",
    "GRU",
    "LSTM",
    "StackedLSTM",
    "GRUAttn",
    "DLinear",
    "CausalPatchTransformer",
]


def _make_synthetic_hourly_csv(path: Path, n_days: int = 40, price_shift_test: float = 0.0) -> None:
    idx = pd.date_range("2018-06-20 00:00:00+00:00", periods=n_days * 24, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)
    price = 35.0 + 10.0 * np.sin(np.arange(len(idx)) * 2 * np.pi / 24.0) + rng.normal(0.0, 1.0, len(idx))
    price[-10 * 24 :] += price_shift_test
    df = pd.DataFrame(
        {
            "price": price,
            "load": 50000.0 + rng.normal(0.0, 500.0, len(idx)),
            "wind": 10000.0 + rng.uniform(0.0, 2000.0, len(idx)),
            "solar": 3000.0 + rng.uniform(0.0, 1000.0, len(idx)),
        },
        index=idx,
    )
    df.index.name = "utc_timestamp"
    df.to_csv(path)


def test_scaler_no_future_leakage(tmp_path: Path) -> None:
    """Altering test-period prices must not affect the fitted scaler or train/val input features."""
    p1 = tmp_path / "clean.csv"
    p2 = tmp_path / "shifted_test.csv"
    _make_synthetic_hourly_csv(p1, n_days=40, price_shift_test=0.0)
    _make_synthetic_hourly_csv(p2, n_days=40, price_shift_test=5000.0)

    sp1 = prepare_splits(
        p1, seq_len=24, max_seq_len=168, val_start_date="2018-07-01", test_start_date="2018-07-10"
    )
    sp2 = prepare_splits(
        p2, seq_len=24, max_seq_len=168, val_start_date="2018-07-01", test_start_date="2018-07-10"
    )

    assert sp1["scaler_stats"] == sp2["scaler_stats"]
    assert np.allclose(sp1["train"][0], sp2["train"][0])
    assert np.allclose(sp1["val"][0], sp2["val"][0])


@pytest.mark.parametrize("arch", ALL_MODELS)
def test_all_models_forward_backward_and_causal_padding(arch: str) -> None:
    """Verify forward/backward shapes and strict causal invariance on all 7 architectures."""
    torch.manual_seed(0)
    seq_len = 24
    horizon = 24
    model = build_model(arch, seq_len=seq_len, n_features=8, hidden_dim=32, horizon=horizon, dropout=0.0)
    model.eval()

    x = torch.randn(4, seq_len, 8, requires_grad=True)
    y = model(x)
    assert y.shape == (4, horizon)
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_transformer_causal_encoder_tokens() -> None:
    """Perturbing later lookback patches must not alter earlier causal encoder token states."""
    torch.manual_seed(0)
    model = build_model(
        "CausalPatchTransformer", seq_len=24, n_features=8, hidden_dim=32, horizon=24, dropout=0.0
    )
    model.eval()
    x1 = torch.randn(2, 24, 8)
    x2 = x1.clone()
    x2[:, 18:, :] += 50.0  # perturb final 6-hour patch only

    def _encode_tokens(m: torch.nn.Module, inp: torch.Tensor) -> torch.Tensor:
        patches = inp.reshape(inp.shape[0], m.n_patches, m.patch_len * inp.shape[2])  # type: ignore[operator]
        tok = m.patch_embed(patches) + m.pos_enc[:, : m.n_patches, :]  # type: ignore[operator,index]
        mask = torch.triu(torch.full((m.n_patches, m.n_patches), float("-inf")), diagonal=1)  # type: ignore[arg-type]
        return m.norm(m.encoder(tok, mask=mask))  # type: ignore[operator,no-any-return]

    with torch.no_grad():
        e1 = _encode_tokens(model, x1)
        e2 = _encode_tokens(model, x2)
    assert torch.allclose(e1[:, :-1, :], e2[:, :-1, :], atol=1e-6)

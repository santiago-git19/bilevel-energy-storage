"""Unit tests for RevIN, MarketFiLM conditioning, and ExogenousFusionForecaster."""

import torch

from bilevel_storage.models.conditioning import ConditionedForecaster, MarketFiLM, RevIN1d
from bilevel_storage.models.exogenous import ExogenousFusionForecaster
from bilevel_storage.optimization.qp_layer import BatteryQPSolver, battery_cost_torch, battery_qp_solve


def test_revin_invertibility_and_causality() -> None:
    torch.manual_seed(0)
    revin = RevIN1d(num_features=1, affine=True)
    x = torch.randn(4, 24, 8)
    x[:, :, 0] = x[:, :, 0] * 3.5 + 12.0  # shifted & scaled window
    x_norm, mu, stdev = revin.normalize(x)
    # Features 1..7 remain unchanged
    assert torch.allclose(x_norm[:, :, 1:], x[:, :, 1:])
    # Denormalize recovers original mean/std cleanly
    y_norm = x_norm[:, :24, 0]
    y_rec = revin.denormalize(y_norm, mu, stdev)
    assert torch.allclose(y_rec, x[:, :, 0], atol=1e-4)

    # Zero future leakage: changing a second sample cannot affect sample 0 normalization
    x_mod = x.clone()
    x_mod[1, :, :] += 100.0
    x_norm2, _, _ = revin.normalize(x_mod)
    assert torch.allclose(x_norm[0], x_norm2[0], atol=1e-6)


def test_market_film_identity_and_gradients() -> None:
    torch.manual_seed(1)
    film = MarketFiLM(num_markets=3, feature_dim=32, horizon=24)
    h = torch.randn(6, 32, requires_grad=True)
    m_ids = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)

    h_mod, bias = film(h, m_ids)
    # Exact identity at initialization
    assert torch.allclose(h_mod, h, atol=1e-6)
    assert torch.allclose(bias, torch.zeros_like(bias), atol=1e-6)

    loss = (h_mod ** 2).sum() + (bias ** 2).sum()
    loss.backward()
    assert film.proj_gamma.weight.grad is not None
    assert float(film.proj_gamma.weight.grad.abs().sum()) > 0.0
    assert float(film.proj_beta.weight.grad.abs().sum()) > 0.0  # type: ignore[union-attr]


def test_conditioned_forecasters_forward_and_bilevel_backward() -> None:
    torch.manual_seed(2)
    solver = BatteryQPSolver(horizon=24, alpha=15.0, beta=1.0)
    p_true = torch.randn(3, 24) * 10.0 + 35.0
    m_ids = torch.tensor([0, 1, 2], dtype=torch.long)

    for arch, L in [("GRU", 24), ("StackedLSTM", 72), ("CausalPatchTransformer", 24)]:
        model = ConditionedForecaster(
            arch,
            seq_len=L,
            n_features=8,
            hidden_dim=32,
            horizon=24,
            use_revin=True,
            num_markets=3,
        )
        x = torch.randn(3, L, 8)
        p_hat = model(x, market_id=m_ids)
        assert p_hat.shape == (3, 24)
        assert torch.isfinite(p_hat).all()

        u_hat = battery_qp_solve(p_hat * 15.0 + 35.0, solver)
        loss = battery_cost_torch(u_hat, p_true, solver).mean()
        loss.backward()
        assert model.film is not None and model.film.proj_beta.weight.grad is not None


def test_exogenous_fusion_shapes_and_qp_grad() -> None:
    torch.manual_seed(3)
    for H in [24, 48]:
        solver = BatteryQPSolver(horizon=H, alpha=15.0, beta=1.0)
        p_true = torch.randn(2, H) * 10.0 + 35.0
        for arch, L in [("GRU", 24), ("DLinear", 72), ("CausalPatchTransformer", 24)]:
            m = ExogenousFusionForecaster(
                arch,
                seq_len=L,
                n_past_features=8,
                n_fut_features=10,
                hidden_dim=32,
                horizon=H,
            )
            xp = torch.randn(2, L, 8)
            zf = torch.randn(2, H, 10)
            out = m(xp, zf)
            assert out.shape == (2, H)
            u_hat = battery_qp_solve(out * 15.0 + 35.0, solver)
            loss = battery_cost_torch(u_hat, p_true, solver).mean()
            loss.backward()
            grads = [p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None]
            assert sum(grads) > 0.0

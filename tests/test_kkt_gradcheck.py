"""Finite-difference verification of the implicit KKT backward pass."""

from __future__ import annotations

import numpy as np
import torch

from bilevel_storage.optimization.qp_layer import BatteryQPSolver, battery_qp_solve


def test_kkt_gradcheck_h24_fixed_s0() -> None:
    """Verify exact KKT gradients on 24h QP with fixed initial SoC."""
    rng = np.random.default_rng(0)
    prices_np = rng.uniform(15.0, 65.0, size=(3, 24)).astype(np.float64)
    solver = BatteryQPSolver(
        horizon=24, alpha=15.0, beta=1.0, eps_abs=1e-11, eps_rel=1e-11, max_iter=30000, kkt_reg=1e-10
    )
    p = torch.tensor(prices_np, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: battery_qp_solve(x, solver),
        (p,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_kkt_gradcheck_h48_variable_s0() -> None:
    """Verify exact KKT gradients on 48h QP when initial SoC varies per sample."""
    rng = np.random.default_rng(1)
    prices_np = rng.uniform(10.0, 70.0, size=(2, 48)).astype(np.float64)
    s0_batch = np.array([0.22, 0.78], dtype=np.float64)
    solver = BatteryQPSolver(
        horizon=48, alpha=15.0, beta=1.0, eps_abs=1e-11, eps_rel=1e-11, max_iter=30000, kkt_reg=1e-10
    )
    p = torch.tensor(prices_np, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: battery_qp_solve(x, solver, s0_batch=s0_batch),
        (p,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

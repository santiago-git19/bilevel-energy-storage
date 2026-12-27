"""Feasibility checks for 24h QP constraints and 48h Rolling-Horizon MPC SoC continuity."""

from __future__ import annotations

import numpy as np

from bilevel_storage.optimization.mpc import run_rolling_mpc
from bilevel_storage.optimization.qp_layer import BatteryQPSolver


def test_qp_24h_constraints_hold() -> None:
    """Verify power limits, SoC envelope, and daily energy balance across random regimes."""
    rng = np.random.default_rng(123)
    prices = rng.normal(35.0, 25.0, size=(32, 24))
    solver = BatteryQPSolver(horizon=24, alpha=15.0, beta=1.0, u_max=0.25, s_max=1.0, s0=0.5, s_ref=0.5)
    u_batch, _, _, _ = solver.solve_batch(prices)

    assert np.all(u_batch <= solver.u_max + 1e-5)
    assert np.all(u_batch >= -solver.u_max - 1e-5)

    soc = solver.s0 + u_batch @ solver.L.T
    assert np.all(soc <= solver.s_max + 1e-5)
    assert np.all(soc >= -1e-5)
    assert np.allclose(u_batch.sum(axis=1), 0.0, atol=1e-5)


def test_rolling_mpc_48h_soc_continuity() -> None:
    """Verify overnight SoC continuity s0[d+1] == s24[d] and feasibility in 48h MPC."""
    rng = np.random.default_rng(99)
    p_pred = rng.normal(35.0, 20.0, size=(15, 48))
    p_true = p_pred + rng.normal(0.0, 5.0, size=(15, 48))
    solver_48 = BatteryQPSolver(horizon=48, alpha=15.0, beta=1.0, u_max=0.25, s_max=1.0, s0=0.5, s_ref=0.5)

    res = run_rolling_mpc(p_pred, p_true, solver_48, s0_init=0.5)
    u_exec = res["u_exec"]
    soc_traj = res["soc_traj"]
    soc_init = res["soc_init"]
    soc_end = res["soc_end"]

    assert np.all(u_exec <= solver_48.u_max + 1e-5)
    assert np.all(u_exec >= -solver_48.u_max - 1e-5)
    assert np.all(soc_traj <= solver_48.s_max + 1e-5)
    assert np.all(soc_traj >= -1e-5)
    # Initial SoC on day d+1 must equal ending SoC on day d
    assert np.allclose(soc_init[1:], soc_end[:-1], atol=1e-6)

"""Sequential 48-hour Rolling-Horizon Model Predictive Control (MPC) simulator."""

from __future__ import annotations

from typing import Any

import numpy as np

from bilevel_storage.optimization.qp_layer import BatteryQPSolver


def run_rolling_mpc(
    p_pred_48: np.ndarray,
    p_true_48: np.ndarray,
    solver_48: BatteryQPSolver,
    s0_init: float = 0.5,
) -> dict[str, Any]:
    """
    Simulate sequential 48-hour Rolling-Horizon MPC over consecutive days.

    At each day d:
      1. Solve the 48-hour QP initialized at the realized SoC s0 = s24[d-1].
      2. Execute the first 24 hours u_exec = u_48[:24].
      3. Evaluate realized 24-hour operational cost (energy + quadratic wear/deviation) under p_true_48[d, :24].
      4. Carry s_next = s0 + sum(u_exec) cleanly to day d+1.
    """
    if p_pred_48.ndim != 2 or p_pred_48.shape[1] != 48:
        raise ValueError(f"Expected (N, 48) predictions, got {p_pred_48.shape}")
    if solver_48.H != 48:
        raise ValueError(f"Expected a 48h solver, got H={solver_48.H}")

    n_days = p_pred_48.shape[0]
    u_exec_all = np.empty((n_days, 24), dtype=np.float64)
    soc_init_all = np.empty(n_days, dtype=np.float64)
    soc_end_all = np.empty(n_days, dtype=np.float64)
    soc_traj_all = np.empty((n_days, 24), dtype=np.float64)
    daily_costs = np.empty(n_days, dtype=np.float64)

    L24 = solver_48.L[:24, :24]
    cur_s0 = float(s0_init)

    for d in range(n_days):
        soc_init_all[d] = cur_s0
        # Solve 48h QP from cur_s0 to terminal target s_ref (leaving hour 24 unconstrained within [0, S_max])
        u48, _, _, _ = solver_48.solve_one(p_pred_48[d], s0_val=cur_s0, s_term=solver_48.s_ref)
        u24 = u48[:24]
        soc24 = cur_s0 + L24 @ u24
        p24 = p_true_48[d, :24].astype(np.float64)

        cost24 = (
            float(np.dot(p24, u24))
            + 0.5 * solver_48.alpha * float(np.sum(u24 ** 2))
            + 0.5 * solver_48.beta * float(np.sum((soc24 - solver_48.s_ref) ** 2))
        )

        u_exec_all[d] = u24
        soc_traj_all[d] = soc24
        daily_costs[d] = cost24
        cur_s0 = float(np.clip(soc24[-1], 0.0, solver_48.s_max))
        soc_end_all[d] = cur_s0

    daily_profits = -daily_costs
    return {
        "u_exec": u_exec_all,
        "soc_init": soc_init_all,
        "soc_end": soc_end_all,
        "soc_traj": soc_traj_all,
        "daily_costs": daily_costs,
        "daily_profits": daily_profits,
        "mean_daily_profit": float(np.mean(daily_profits)),
        "total_annual_profit": float(np.sum(daily_profits)),
        "mean_daily_cost": float(np.mean(daily_costs)),
    }

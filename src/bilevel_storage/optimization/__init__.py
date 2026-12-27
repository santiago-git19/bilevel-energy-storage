"""Optimization layers and Rolling-Horizon MPC evaluation."""

from bilevel_storage.optimization.mpc import run_rolling_mpc
from bilevel_storage.optimization.qp_layer import (
    BatteryQPSolver,
    battery_cost_numpy,
    battery_cost_torch,
    battery_qp_solve,
    precompute_oracle,
)

__all__ = [
    "BatteryQPSolver",
    "battery_cost_numpy",
    "battery_cost_torch",
    "battery_qp_solve",
    "precompute_oracle",
    "run_rolling_mpc",
]

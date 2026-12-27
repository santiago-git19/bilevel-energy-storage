"""Pre-factorized OSQP battery arbitrage solver with exact KKT implicit differentiation."""

from __future__ import annotations

from typing import Any

import numpy as np
import osqp
import scipy.sparse as sp
import torch


class BatteryQPSolver:
    """Strictly convex H-hour battery QP solved via pre-factorized OSQP and KKT backward."""

    def __init__(
        self,
        horizon: int = 24,
        alpha: float = 15.0,
        beta: float = 1.0,
        u_max: float = 0.25,
        s_max: float = 1.0,
        s0: float = 0.5,
        s_ref: float = 0.5,
        eps_abs: float = 1e-8,
        eps_rel: float = 1e-8,
        max_iter: int = 10000,
        kkt_reg: float = 1e-8,
    ) -> None:
        self.H = int(horizon)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.u_max = float(u_max)
        self.s_max = float(s_max)
        self.s0 = float(s0)
        self.s_ref = float(s_ref)
        self.kkt_reg = float(kkt_reg)

        self.L = np.tril(np.ones((self.H, self.H), dtype=np.float64))
        self.Q = self.alpha * np.eye(self.H, dtype=np.float64) + self.beta * (self.L.T @ self.L)
        self.LT_ones = self.L.T @ np.ones(self.H, dtype=np.float64)

        # Compact non-redundant constraints (2*H rows):
        #   0..H-1       : power bounds -u_max <= u <= u_max
        #   H..2H-2      : intermediate SoC 0 <= s0 + (Lu)_h <= s_max (h=0..H-2)
        #   2H-1         : terminal balance 1^T u = s_ref - s0
        A_power = np.eye(self.H, dtype=np.float64)
        A_soc = self.L[:-1, :]
        A_bal = np.ones((1, self.H), dtype=np.float64)
        self.A = np.vstack([A_power, A_soc, A_bal])
        self.n_cons = self.A.shape[0]

        self._l_base, self._u_base = self._make_bounds(self.s0)

        P_csc = sp.csc_matrix(np.triu(self.Q))
        A_csc = sp.csc_matrix(self.A)
        self._prob = osqp.OSQP()
        self._prob.setup(
            P=P_csc,
            q=np.zeros(self.H, dtype=np.float64),
            A=A_csc,
            l=self._l_base.copy(),
            u=self._u_base.copy(),
            verbose=False,
            warm_start=True,
            eps_abs=eps_abs,
            eps_rel=eps_rel,
            max_iter=max_iter,
        )

    def _make_bounds(self, s0_val: float, s_term: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        target = self.s_ref if s_term is None else float(s_term)
        l_vec = np.concatenate([
            np.full(self.H, -self.u_max, dtype=np.float64),
            np.full(self.H - 1, -float(s0_val), dtype=np.float64),
            np.array([target - float(s0_val)], dtype=np.float64),
        ])
        u_vec = np.concatenate([
            np.full(self.H, self.u_max, dtype=np.float64),
            np.full(self.H - 1, self.s_max - float(s0_val), dtype=np.float64),
            np.array([target - float(s0_val)], dtype=np.float64),
        ])
        return l_vec, u_vec

    def solve_one(
        self,
        p_vec: np.ndarray,
        s0_val: float | None = None,
        s_term: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve a single H-hour instance and return (u*, lam*, l_vec, u_vec)."""
        s0_use = self.s0 if s0_val is None else float(s0_val)
        q_vec = p_vec.astype(np.float64) + self.beta * (s0_use - self.s_ref) * self.LT_ones
        if abs(s0_use - self.s0) < 1e-12 and (s_term is None or abs(s_term - self.s_ref) < 1e-12):
            l_vec, u_vec = self._l_base, self._u_base
            self._prob.update(q=q_vec, l=l_vec, u=u_vec)
        else:
            l_vec, u_vec = self._make_bounds(s0_use, s_term=s_term)
            self._prob.update(q=q_vec, l=l_vec, u=u_vec)

        res = self._prob.solve()
        if res.x is None or res.info.status_val not in (1, 2):
            self._prob.warm_start(x=np.zeros(self.H), y=np.zeros(self.n_cons))
            res = self._prob.solve()
        u_star = np.asarray(res.x, dtype=np.float64).copy()
        lam_star = np.asarray(res.y, dtype=np.float64).copy()
        return u_star, lam_star, l_vec, u_vec

    def solve_batch(
        self,
        p_batch: np.ndarray,
        s0_batch: np.ndarray | None = None,
        s_term: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve a batch (B, H) sequentially on CPU using the pre-factorized OSQP workspace."""
        B = p_batch.shape[0]
        u_batch = np.empty((B, self.H), dtype=np.float64)
        lam_batch = np.empty((B, self.n_cons), dtype=np.float64)
        l_batch = np.empty((B, self.n_cons), dtype=np.float64)
        u_bnd_batch = np.empty((B, self.n_cons), dtype=np.float64)
        for i in range(B):
            s0_i = None if s0_batch is None else float(s0_batch[i])
            u_i, lam_i, lv, uv = self.solve_one(p_batch[i], s0_val=s0_i, s_term=s_term)
            u_batch[i] = u_i
            lam_batch[i] = lam_i
            l_batch[i] = lv
            u_bnd_batch[i] = uv
        return u_batch, lam_batch, l_batch, u_bnd_batch

    def kkt_backward_one(
        self,
        u_star: np.ndarray,
        lam_star: np.ndarray,
        grad_u: np.ndarray,
        l_vec: np.ndarray,
        u_vec: np.ndarray,
    ) -> np.ndarray:
        """Compute exact implicit gradient dL/dp = dL/dq by solving the active reduced KKT system."""
        Au = self.A @ u_star
        slack_u = u_vec - Au
        slack_l = Au - l_vec

        tol_lam = 1e-6
        tol_slack = 1e-5
        active_ineq = (
            (np.abs(lam_star[:-1]) > tol_lam)
            & ((slack_u[:-1] < tol_slack) | (slack_l[:-1] < tol_slack))
        )
        active_idx = list(np.where(active_ineq)[0]) + [self.n_cons - 1]
        C = self.A[active_idx, :]
        m = C.shape[0]

        KKT = np.zeros((self.H + m, self.H + m), dtype=np.float64)
        KKT[: self.H, : self.H] = self.Q
        KKT[: self.H, self.H :] = C.T
        KKT[self.H :, : self.H] = C
        KKT[self.H :, self.H :] = -self.kkt_reg * np.eye(m, dtype=np.float64)

        rhs = np.zeros(self.H + m, dtype=np.float64)
        rhs[: self.H] = -grad_u

        try:
            sol = np.linalg.solve(KKT, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(KKT, rhs, rcond=None)
        return sol[: self.H]


class _BatteryQPFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        p_hat: torch.Tensor,
        solver: BatteryQPSolver,
        s0_batch: np.ndarray | None,
    ) -> torch.Tensor:
        p_np = p_hat.detach().cpu().numpy().astype(np.float64)
        squeeze = p_np.ndim == 1
        if squeeze:
            p_np = p_np[None, :]
            if s0_batch is not None and np.ndim(s0_batch) == 0:
                s0_batch = np.array([float(s0_batch)], dtype=np.float64)

        u_np, lam_np, l_np, ub_np = solver.solve_batch(p_np, s0_batch=s0_batch)
        ctx.solver = solver
        ctx.u_np = u_np
        ctx.lam_np = lam_np
        ctx.l_np = l_np
        ctx.ub_np = ub_np
        ctx.squeeze = squeeze
        ctx.dtype = p_hat.dtype
        ctx.device = p_hat.device

        out_np = u_np[0] if squeeze else u_np
        return torch.as_tensor(out_np, dtype=p_hat.dtype).to(p_hat.device)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None, None]:  # type: ignore[override]
        grad_u = grad_outputs[0]
        solver: BatteryQPSolver = ctx.solver
        g_np = grad_u.detach().cpu().numpy().astype(np.float64)
        if ctx.squeeze:
            g_np = g_np[None, :]
        B = g_np.shape[0]
        grad_p = np.empty_like(g_np)
        for i in range(B):
            grad_p[i] = solver.kkt_backward_one(
                ctx.u_np[i], ctx.lam_np[i], g_np[i], ctx.l_np[i], ctx.ub_np[i]
            )
        out_g = grad_p[0] if ctx.squeeze else grad_p
        return torch.as_tensor(out_g, dtype=ctx.dtype).to(ctx.device), None, None


def battery_qp_solve(
    p_hat: torch.Tensor,
    solver: BatteryQPSolver,
    s0_batch: np.ndarray | None = None,
) -> torch.Tensor:
    """Differentiable map p_hat -> u*(p_hat) via pre-factorized OSQP and KKT backward."""
    res: torch.Tensor = _BatteryQPFunction.apply(p_hat, solver, s0_batch)
    return res


def battery_cost_torch(
    u: torch.Tensor,
    p_true: torch.Tensor,
    solver: BatteryQPSolver,
    s0: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute true operational cost J(u, p_true) for each sample in a batch (B, H)."""
    L_t = torch.as_tensor(solver.L, dtype=u.dtype, device=u.device)
    s0_val: float | torch.Tensor = solver.s0 if s0 is None else s0
    if isinstance(s0_val, torch.Tensor):
        s0_t = s0_val.to(dtype=u.dtype, device=u.device).view(-1, 1)
    else:
        s0_t = torch.full((1, 1), float(s0_val), dtype=u.dtype, device=u.device)
    soc_dev = u @ L_t.T + (s0_t - solver.s_ref)
    return (
        (p_true * u).sum(dim=-1)
        + 0.5 * solver.alpha * (u ** 2).sum(dim=-1)
        + 0.5 * solver.beta * (soc_dev ** 2).sum(dim=-1)
    )


def battery_cost_numpy(
    u: np.ndarray,
    p_true: np.ndarray,
    solver: BatteryQPSolver,
    s0: float | np.ndarray | None = None,
) -> np.ndarray:
    """NumPy version of J(u, p_true) supporting scalar or per-sample s0."""
    s0_arr = (
        np.full((u.shape[0], 1), solver.s0, dtype=np.float64)
        if s0 is None
        else np.asarray(s0, dtype=np.float64).reshape(-1, 1)
    )
    soc_dev = u @ solver.L.T + (s0_arr - solver.s_ref)
    cost = (
        (p_true * u).sum(axis=-1)
        + 0.5 * solver.alpha * (u ** 2).sum(axis=-1)
        + 0.5 * solver.beta * (soc_dev ** 2).sum(axis=-1)
    )
    return np.asarray(cost, dtype=np.float64)


def precompute_oracle(
    prices_raw: np.ndarray,
    solver: BatteryQPSolver,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute optimal oracle dispatch u*(p) and cost J(u*(p), p) for a split."""
    u_oracle, _, _, _ = solver.solve_batch(prices_raw)
    cost_oracle = battery_cost_numpy(u_oracle, prices_raw, solver)
    return u_oracle, cost_oracle

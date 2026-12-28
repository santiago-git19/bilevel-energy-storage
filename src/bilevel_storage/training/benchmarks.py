"""Engineering benchmarks comparing pre-factorized OSQP-KKT against qpth and CVXPY."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from bilevel_storage.optimization.qp_layer import (
    BatteryQPSolver,
    battery_cost_torch,
    battery_qp_solve,
)


def benchmark_qp_solvers(
    p_train: np.ndarray,
    alpha: float = 15.0,
    beta: float = 1.0,
    u_max: float = 0.25,
    s_max: float = 1.0,
    s0: float = 0.5,
    s_ref: float = 0.5,
    batch_size: int = 64,
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare latency and numerical agreement of OSQP-KKT vs. qpth (OptNet) and naive CVXPY."""
    try:
        from qpth.qp import QPFunction
    except ImportError as exc:
        raise ImportError(
            "Install optional [bench] extras (`pip install -e .[bench]`) to run solver benchmarks."
        ) from exc

    horizon = p_train.shape[1]
    n_batches = max(1, len(p_train) // batch_size)
    batches_np = [
        p_train[i * batch_size : (i + 1) * batch_size].astype(np.float32) for i in range(n_batches)
    ]
    rng = np.random.default_rng(seed)
    preds_np = [b + rng.normal(0.0, 4.0, size=b.shape).astype(np.float32) for b in batches_np]

    solver_osqp = BatteryQPSolver(
        horizon=horizon, alpha=alpha, beta=beta, u_max=u_max, s_max=s_max, s0=s0, s_ref=s_ref
    )

    L_mat = np.tril(np.ones((horizon, horizon), dtype=np.float64))
    Q_np = alpha * np.eye(horizon, dtype=np.float64) + beta * (L_mat.T @ L_mat)
    G_np = np.vstack([np.eye(horizon), -np.eye(horizon), L_mat[:-1], -L_mat[:-1]])
    h_np = np.concatenate(
        [
            np.full(horizon, u_max),
            np.full(horizon, u_max),
            np.full(horizon - 1, s_max - s0),
            np.full(horizon - 1, s0),
        ]
    )
    A_np = np.ones((1, horizon), dtype=np.float64)
    b_np = np.zeros(1, dtype=np.float64)

    Q_cpu = torch.tensor(Q_np, dtype=torch.float32)
    G_cpu = torch.tensor(G_np, dtype=torch.float32)
    h_cpu = torch.tensor(h_np, dtype=torch.float32)
    A_cpu = torch.tensor(A_np, dtype=torch.float32)
    b_cpu = torch.tensor(b_np, dtype=torch.float32)
    qpth_layer = QPFunction(verbose=-1)

    ph_64 = torch.tensor(preds_np[0], dtype=torch.float64, requires_grad=True)
    pt_64 = torch.tensor(batches_np[0], dtype=torch.float64)
    u_o64 = battery_qp_solve(ph_64, solver_osqp)
    battery_cost_torch(u_o64, pt_64, solver_osqp).mean().backward()
    assert ph_64.grad is not None
    g_o64 = ph_64.grad.detach().numpy().copy()

    ph_q64 = torch.tensor(preds_np[0], dtype=torch.float64, requires_grad=True)
    u_q64 = QPFunction(verbose=-1)(
        Q_cpu.double(), ph_q64, G_cpu.double(), h_cpu.double(), A_cpu.double(), b_cpu.double()
    )
    battery_cost_torch(u_q64, pt_64, solver_osqp).mean().backward()
    assert ph_q64.grad is not None
    g_q64 = ph_q64.grad.detach().numpy().copy()

    def _bench(fn: Any, is_cuda: bool = False) -> dict[str, Any]:
        _ = fn(1)
        if is_cuda:
            torch.cuda.synchronize()
        tf1, tb1, _ = fn(1)
        if is_cuda:
            torch.cuda.synchronize()
        limit = n_batches if (tf1 + tb1) * n_batches <= 25.0 else min(3, n_batches)
        scale = float(n_batches) / float(limit)
        fwds, bwds, tots, vrams = [], [], [], []
        for _ in range(n_repeats):
            if is_cuda:
                torch.cuda.reset_peak_memory_stats()
            tf, tb, vram = fn(limit)
            fwds.append(tf * scale)
            bwds.append(tb * scale)
            tots.append((tf + tb) * scale)
            vrams.append(vram)
        return {
            "fwd_epoch_s_mean": float(np.mean(fwds)),
            "bwd_epoch_s_mean": float(np.mean(bwds)),
            "total_epoch_s_mean": float(np.mean(tots)),
            "total_epoch_s_std": float(np.std(tots)),
            "total_batch_ms_mean": float(1000.0 * np.mean(tots) / n_batches),
            "peak_vram_mb": float(np.max(vrams)),
        }

    def run_osqp(limit: int) -> tuple[float, float, float]:
        tf, tb = 0.0, 0.0
        for pb, pt in zip(preds_np[:limit], batches_np[:limit], strict=True):
            ph = torch.tensor(pb, dtype=torch.float32, requires_grad=True)
            pt_t = torch.tensor(pt, dtype=torch.float32)
            t0 = time.perf_counter()
            u = battery_qp_solve(ph, solver_osqp)
            t1 = time.perf_counter()
            battery_cost_torch(u, pt_t, solver_osqp).mean().backward()
            t2 = time.perf_counter()
            tf += t1 - t0
            tb += t2 - t1
        return tf, tb, 0.0

    def run_qpth_cpu(limit: int) -> tuple[float, float, float]:
        tf, tb = 0.0, 0.0
        for pb, pt in zip(preds_np[:limit], batches_np[:limit], strict=True):
            ph = torch.tensor(pb, dtype=torch.float32, requires_grad=True)
            pt_t = torch.tensor(pt, dtype=torch.float32)
            t0 = time.perf_counter()
            u = qpth_layer(Q_cpu, ph, G_cpu, h_cpu, A_cpu, b_cpu)
            t1 = time.perf_counter()
            battery_cost_torch(u, pt_t, solver_osqp).mean().backward()
            t2 = time.perf_counter()
            tf += t1 - t0
            tb += t2 - t1
        return tf, tb, 0.0

    res_osqp = _bench(run_osqp, is_cuda=False)
    res_qpth_cpu = _bench(run_qpth_cpu, is_cuda=False)
    out: dict[str, Any] = {
        "batch_size": batch_size,
        "n_batches_per_epoch": n_batches,
        "agreement_vs_qpth": {
            "max_u_diff": float(np.max(np.abs(u_o64.detach().numpy() - u_q64.detach().numpy()))),
            "max_grad_diff": float(np.max(np.abs(g_o64 - g_q64))),
            "frobenius_rel_grad_diff": float(np.linalg.norm(g_o64 - g_q64) / (np.linalg.norm(g_q64) + 1e-12)),
        },
        "osqp_kkt": res_osqp,
        "qpth_cpu": res_qpth_cpu,
        "speedup_osqp_vs_qpth_cpu": float(
            res_qpth_cpu["total_epoch_s_mean"] / res_osqp["total_epoch_s_mean"]
        ),
    }

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        Q_g, G_g, h_g, A_g, b_g = Q_cpu.to(dev), G_cpu.to(dev), h_cpu.to(dev), A_cpu.to(dev), b_cpu.to(dev)

        def run_qpth_cuda(limit: int) -> tuple[float, float, float]:
            tf, tb = 0.0, 0.0
            for pb, pt in zip(preds_np[:limit], batches_np[:limit], strict=True):
                ph = torch.tensor(pb, dtype=torch.float32, device=dev, requires_grad=True)
                pt_t = torch.tensor(pt, dtype=torch.float32, device=dev)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                u = qpth_layer(Q_g, ph, G_g, h_g, A_g, b_g)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                battery_cost_torch(u, pt_t, solver_osqp).mean().backward()
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                tf += t1 - t0
                tb += t2 - t1
            vram = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))
            return tf, tb, vram

        res_qpth_cuda = _bench(run_qpth_cuda, is_cuda=True)
        out["qpth_cuda"] = res_qpth_cuda
        out["speedup_osqp_vs_qpth_cuda"] = float(
            res_qpth_cuda["total_epoch_s_mean"] / res_osqp["total_epoch_s_mean"]
        )

    return out


def benchmark_osqp_vs_cvxpylayers(
    p_train: np.ndarray,
    alpha: float = 15.0,
    beta: float = 1.0,
    u_max: float = 0.25,
    s_max: float = 1.0,
    s0: float = 0.5,
    s_ref: float = 0.5,
    batch_size: int = 64,
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare latency and numerical agreement of OSQP-KKT vs. DPP CvxpyLayer (Linux/macOS)."""
    try:
        import cvxpy as cp
        from cvxpylayers.torch import CvxpyLayer
    except ImportError as exc:
        raise ImportError(
            "Install optional [bench] extras (`pip install -e .[bench]`) to run cvxpylayers benchmarks."
        ) from exc

    horizon = p_train.shape[1]
    n_batches = max(1, len(p_train) // batch_size)
    batches_np = [
        p_train[i * batch_size : (i + 1) * batch_size].astype(np.float32) for i in range(n_batches)
    ]
    rng = np.random.default_rng(seed)
    preds_np = [b + rng.normal(0.0, 4.0, size=b.shape).astype(np.float32) for b in batches_np]

    solver_osqp = BatteryQPSolver(
        horizon=horizon, alpha=alpha, beta=beta, u_max=u_max, s_max=s_max, s0=s0, s_ref=s_ref
    )

    L_mat = np.tril(np.ones((horizon, horizon), dtype=np.float64))
    u_var = cp.Variable(horizon)
    p_param = cp.Parameter(horizon)
    obj = cp.Minimize(
        p_param @ u_var
        + 0.5 * alpha * cp.sum_squares(u_var)
        + 0.5 * beta * cp.sum_squares(L_mat @ u_var + (s0 - s_ref))
    )
    cons = [
        u_var >= -u_max,
        u_var <= u_max,
        s0 + L_mat @ u_var >= 0.0,
        s0 + L_mat @ u_var <= s_max,
        cp.sum(u_var) == 0.0,
    ]
    prob = cp.Problem(obj, cons)
    cvx_layer = CvxpyLayer(prob, parameters=[p_param], variables=[u_var])

    ph0 = torch.tensor(preds_np[0], dtype=torch.float32, requires_grad=True)
    pt0 = torch.tensor(batches_np[0], dtype=torch.float32)
    u_osqp = battery_qp_solve(ph0, solver_osqp)
    battery_cost_torch(u_osqp, pt0, solver_osqp).mean().backward()
    assert ph0.grad is not None
    g_osqp = ph0.grad.detach().numpy().copy()

    ph1 = torch.tensor(preds_np[0], dtype=torch.float32, requires_grad=True)
    (u_cvx,) = cvx_layer(ph1)
    battery_cost_torch(u_cvx, pt0, solver_osqp).mean().backward()
    assert ph1.grad is not None
    g_cvx = ph1.grad.detach().numpy().copy()

    def run_osqp() -> tuple[float, float]:
        tf, tb = 0.0, 0.0
        for pb, pt in zip(preds_np, batches_np, strict=True):
            ph = torch.tensor(pb, dtype=torch.float32, requires_grad=True)
            pt_t = torch.tensor(pt, dtype=torch.float32)
            t0 = time.perf_counter()
            u = battery_qp_solve(ph, solver_osqp)
            t1 = time.perf_counter()
            battery_cost_torch(u, pt_t, solver_osqp).mean().backward()
            t2 = time.perf_counter()
            tf += t1 - t0
            tb += t2 - t1
        return tf, tb

    def run_cvx(limit_batches: int) -> tuple[float, float]:
        tf, tb = 0.0, 0.0
        for pb, pt in zip(preds_np[:limit_batches], batches_np[:limit_batches], strict=True):
            ph = torch.tensor(pb, dtype=torch.float32, requires_grad=True)
            pt_t = torch.tensor(pt, dtype=torch.float32)
            t0 = time.perf_counter()
            (u,) = cvx_layer(ph)
            t1 = time.perf_counter()
            battery_cost_torch(u, pt_t, solver_osqp).mean().backward()
            t2 = time.perf_counter()
            tf += t1 - t0
            tb += t2 - t1
        scale = n_batches / float(limit_batches)
        return tf * scale, tb * scale

    _ = run_osqp()
    _ = run_cvx(1)
    pf, pb = run_cvx(1)
    cvx_batches = n_batches if (pf + pb) <= 15.0 else min(4, n_batches)

    osqp_fwd, osqp_bwd, osqp_tot = [], [], []
    cvx_fwd, cvx_bwd, cvx_tot = [], [], []
    for _ in range(n_repeats):
        tf, tb = run_osqp()
        osqp_fwd.append(tf)
        osqp_bwd.append(tb)
        osqp_tot.append(tf + tb)
        ctf, ctb = run_cvx(cvx_batches)
        cvx_fwd.append(ctf)
        cvx_bwd.append(ctb)
        cvx_tot.append(ctf + ctb)

    return {
        "batch_size": batch_size,
        "n_batches_per_epoch": n_batches,
        "agreement": {
            "max_u_diff": float(np.max(np.abs(u_osqp.detach().numpy() - u_cvx.detach().numpy()))),
            "max_grad_diff": float(np.max(np.abs(g_osqp - g_cvx))),
            "frobenius_rel_grad_diff": float(
                np.linalg.norm(g_osqp - g_cvx) / (np.linalg.norm(g_cvx) + 1e-12)
            ),
        },
        "osqp_kkt": {
            "fwd_epoch_s_mean": float(np.mean(osqp_fwd)),
            "bwd_epoch_s_mean": float(np.mean(osqp_bwd)),
            "total_epoch_s_mean": float(np.mean(osqp_tot)),
            "total_epoch_s_std": float(np.std(osqp_tot)),
        },
        "cvxpylayers": {
            "fwd_epoch_s_mean": float(np.mean(cvx_fwd)),
            "bwd_epoch_s_mean": float(np.mean(cvx_bwd)),
            "total_epoch_s_mean": float(np.mean(cvx_tot)),
            "total_epoch_s_std": float(np.std(cvx_tot)),
        },
        "speedup": {
            "total_x": float(np.mean(cvx_tot) / np.mean(osqp_tot)),
            "fwd_x": float(np.mean(cvx_fwd) / np.mean(osqp_fwd)),
            "bwd_x": float(np.mean(cvx_bwd) / np.mean(osqp_bwd)),
        },
    }

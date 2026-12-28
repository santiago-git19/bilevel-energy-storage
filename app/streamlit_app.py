"""Interactive Streamlit explorer for Bilevel Energy Storage Arbitrage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

try:
    import osqp  # type: ignore[import-untyped]

    HAS_OSQP = True
except ImportError:
    HAS_OSQP = False

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"


def solve_battery_qp(
    price_vec: np.ndarray,
    alpha: float = 15.0,
    beta: float = 1.0,
    u_max: float = 0.25,
    s_max: float = 1.0,
    s0: float = 0.5,
    s_ref: float = 0.5,
) -> np.ndarray:
    """Solve the 24h convex storage dispatch QP using OSQP (or SciPy SLSQP fallback)."""
    p = np.asarray(price_vec, dtype=np.float64).reshape(-1)
    H = p.shape[0]
    L = np.tril(np.ones((H, H), dtype=np.float64))
    Q = alpha * np.eye(H, dtype=np.float64) + beta * (L.T @ L)
    Q = 0.5 * (Q + Q.T)
    q = p + beta * (L.T @ np.full(H, s0 - s_ref, dtype=np.float64))

    if HAS_OSQP:
        A_dense = np.vstack([np.eye(H), L, np.ones((1, H))])
        l_vec = np.concatenate([
            np.full(H, -u_max),
            np.full(H, -s0),
            np.array([0.0]),
        ])
        u_vec = np.concatenate([
            np.full(H, u_max),
            np.full(H, s_max - s0),
            np.array([0.0]),
        ])
        prob = osqp.OSQP()
        prob.setup(
            P=sp.csc_matrix(Q),
            q=q,
            A=sp.csc_matrix(A_dense),
            l=l_vec,
            u=u_vec,
            eps_abs=1e-8,
            eps_rel=1e-8,
            verbose=False,
        )
        res = prob.solve()
        if res.x is not None and res.info.status_val in (1, 2):
            return np.asarray(res.x, dtype=np.float64)

    # Exact SciPy SLSQP fallback for environments without OSQP
    def obj(u: np.ndarray) -> float:
        return float(0.5 * u @ Q @ u + q @ u)

    def grad(u: np.ndarray) -> np.ndarray:
        return Q @ u + q

    constraints = [
        {"type": "eq", "fun": lambda u: float(np.sum(u)), "jac": lambda u: np.ones(H)},
        {"type": "ineq", "fun": lambda u: s0 + L @ u, "jac": lambda u: L},
        {"type": "ineq", "fun": lambda u: s_max - s0 - L @ u, "jac": lambda u: -L},
    ]
    bounds = [(-u_max, u_max)] * H
    res_slsqp = minimize(
        obj,
        np.zeros(H, dtype=np.float64),
        jac=grad,
        bounds=bounds,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-10, "maxiter": 400},
    )
    return np.asarray(res_slsqp.x, dtype=np.float64)


def compute_dispatch_metrics(
    u: np.ndarray,
    p_true: np.ndarray,
    alpha: float = 15.0,
    beta: float = 1.0,
    s0: float = 0.5,
    s_ref: float = 0.5,
) -> dict[str, Any]:
    """Compute SoC trajectory, operational profit, and cost breakdown."""
    soc = s0 + np.cumsum(u)
    revenue = float(-(p_true @ u))
    quad_wear = float(0.5 * alpha * np.sum(u ** 2))
    soc_dev = float(0.5 * beta * np.sum((soc - s_ref) ** 2))
    cost = -revenue + quad_wear + soc_dev
    return {
        "soc": soc,
        "revenue_eur": revenue,
        "wear_penalty_eur": quad_wear + soc_dev,
        "profit_eur": -cost,
        "cost_eur": cost,
    }


def load_demo_bundle() -> dict[str, Any]:
    """Load precomputed 2019 predictions and experiment JSON summaries."""
    npz_path = RESULTS_DIR / "demo_2019_predictions.npz"
    bundle: dict[str, Any] = {"npz": np.load(npz_path, allow_pickle=False)}
    for name in ["exp_mpc_48h.json", "exp_multimarket.json", "bench_qp_solvers.json"]:
        p = RESULTS_DIR / name
        if p.exists():
            bundle[name] = json.loads(p.read_text(encoding="utf-8"))
    return bundle


def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Bilevel Energy Storage Arbitrage",
        page_icon="\u26a1",
        layout="wide",
    )

    st.title("End-to-End Bilevel Optimization for Energy Storage Arbitrage")
    st.markdown(
        "Compare standard **MSE-trained** price forecasters against **Bilevel KKT-trained** "
        "forecasters that backpropagate through an exact convex battery optimizer (`OSQP+KKT`)."
    )

    bundle = load_demo_bundle()
    npz = bundle["npz"]
    dates: list[str] = [str(d) for d in npz["dates"]]
    p_true_all: np.ndarray = npz["p_true"]

    with st.sidebar:
        st.header("Dispatch & Model Controls")
        preset = st.selectbox(
            "Featured 2019 Test Days",
            [
                "Custom date below",
                "2019-04-23 (Negative Spring Prices)",
                "2019-09-30 (High-Spread Autumn Day)",
                "2019-01-24 (Winter Peak)",
            ],
        )
        default_date = "2019-04-23"
        if preset != "Custom date below":
            default_date = preset.split(" ")[0]
        default_idx = dates.index(default_date) if default_date in dates else 0

        selected_date = st.selectbox("2019 Test Date", dates, index=default_idx)
        day_idx = dates.index(selected_date)

        arch = st.selectbox(
            "Forecasting Architecture",
            ["GRU", "MLP", "GRUAttn", "DLinear", "CausalPatchTransformer"],
            index=0,
        )
        gamma = st.select_slider(
            "Bilevel Loss Weight (\u03b3)",
            options=[0.0, 0.25, 0.5, 0.75, 1.0],
            value=1.0,
            format_func=lambda g: (
                f"{g:.2f}" + (" (Pure MSE)" if g == 0 else " (Pure Regret)" if g == 1 else "")
            ),
        )
        alpha = st.slider("Action Penalty (\u03b1)", min_value=1.0, max_value=30.0, value=15.0, step=1.0)
        s0 = st.slider(
            "Initial State of Charge (s\u2080)", min_value=0.1, max_value=0.9, value=0.5, step=0.05
        )
        st.caption(f"QP Solver backend: `{'OSQP' if HAS_OSQP else 'SciPy SLSQP fallback'}`")

    tab1, tab2, tab3 = st.tabs([
        "24h Day-Ahead Arbitrage",
        "48h Rolling-Horizon MPC",
        "Solver & Multi-Market Summary",
    ])

    with tab1:
        p_true = p_true_all[day_idx].astype(np.float64)
        p_mse = npz[f"{arch}_g0.00"][day_idx].astype(np.float64)
        p_bil = npz[f"{arch}_g{gamma:.2f}"][day_idx].astype(np.float64)

        u_ora = solve_battery_qp(p_true, alpha=alpha, s0=s0)
        u_mse = solve_battery_qp(p_mse, alpha=alpha, s0=s0)
        u_bil = solve_battery_qp(p_bil, alpha=alpha, s0=s0)

        m_ora = compute_dispatch_metrics(u_ora, p_true, alpha=alpha, s0=s0)
        m_mse = compute_dispatch_metrics(u_mse, p_true, alpha=alpha, s0=s0)
        m_bil = compute_dispatch_metrics(u_bil, p_true, alpha=alpha, s0=s0)

        reg_mse = m_ora["profit_eur"] - m_mse["profit_eur"]
        rmse_mse = float(np.sqrt(np.mean((p_mse - p_true) ** 2)))
        rmse_bil = float(np.sqrt(np.mean((p_bil - p_true) ** 2)))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Oracle Profit", f"{m_ora['profit_eur']:.2f} EUR/day")
        c2.metric("MSE Dispatch Profit", f"{m_mse['profit_eur']:.2f} EUR/day", f"Regret: {reg_mse:.2f} EUR")
        c3.metric(
            f"Bilevel (\u03b3={gamma:.2f}) Profit",
            f"{m_bil['profit_eur']:.2f} EUR/day",
            f"{m_bil['profit_eur'] - m_mse['profit_eur']:+.2f} EUR vs MSE",
        )
        c4.metric(
            "Forecast RMSE",
            f"{rmse_bil:.2f} EUR/MWh",
            f"{rmse_bil - rmse_mse:+.2f} vs MSE ({rmse_mse:.2f})",
            delta_color="inverse",
        )

        hours = np.arange(24)
        fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
        axes[0].plot(hours, p_true, "k-", lw=2.2, label="True Price")
        axes[0].plot(hours, p_mse, "--", color="#1f77b4", lw=1.8, label=f"{arch} MSE (\u03b3=0.00)")
        axes[0].plot(hours, p_bil, "-", color="#d62728", lw=2.0, label=f"{arch} Bilevel (\u03b3={gamma:.2f})")
        axes[0].set_ylabel("Price (EUR/MWh)")
        axes[0].set_title(
            f"Germany Day-Ahead Dispatch on {selected_date} ({arch}, \u03b1={alpha:.0f}, s\u2080={s0:.2f})"
        )
        axes[0].legend(loc="upper left", ncol=3, frameon=False)
        axes[0].grid(alpha=0.25)

        w = 0.27
        axes[1].bar(hours - w, u_ora, width=w, color="#2ca02c", alpha=0.85, label="Oracle u*")
        axes[1].bar(hours, u_mse, width=w, color="#1f77b4", alpha=0.85, label="MSE u")
        axes[1].bar(
            hours + w, u_bil, width=w, color="#d62728", alpha=0.85, label=f"Bilevel \u03b3={gamma:.2f} u"
        )
        axes[1].axhline(0.0, color="gray", lw=0.8)
        axes[1].set_ylabel("Charge / Discharge (MWh)")
        axes[1].legend(loc="upper left", ncol=3, frameon=False)
        axes[1].grid(alpha=0.25)

        axes[2].plot(hours, m_ora["soc"], "g-", lw=2.0, label="Oracle SoC")
        axes[2].plot(hours, m_mse["soc"], "--", color="#1f77b4", lw=1.8, label="MSE SoC")
        axes[2].plot(hours, m_bil["soc"], "-", color="#d62728", lw=2.0, label="Bilevel SoC")
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].set_ylabel("State of Charge")
        axes[2].set_xlabel("Hour of Day (UTC)")
        axes[2].legend(loc="upper left", ncol=3, frameon=False)
        axes[2].grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        if "exp_mpc_48h.json" not in bundle:
            st.info("`results/exp_mpc_48h.json` is not available yet.")
        else:
            mpc = bundle["exp_mpc_48h.json"]
            st.subheader("48-Hour Rolling-Horizon MPC vs. 24-Hour Decoupled Optimization")
            o24 = mpc["oracle"]["decoupled_24h_mean_profit"]
            o48 = mpc["oracle"]["rolling_48h_mean_profit"]
            st.write(
                f"Across 364 consecutive test days in 2019, relaxing the midnight SoC reset via a 48-hour "
                f"rolling-horizon QP raises Oracle profit from **{o24:.2f}** to **{o48:.2f} EUR/day** "
                f"(**+{mpc['oracle']['rolling_vs_decoupled_pct']:.2f}%**)."
            )
            st.dataframe(
                [
                    {
                        "Architecture": r["arch"],
                        "Gamma": r["gamma"],
                        "24h Decoupled (EUR/d)": round(r["profit_24h_mean"], 3),
                        "48h MPC (EUR/d)": round(r["profit_48h_mpc_mean"], 3),
                        "MPC Gain (EUR/d)": round(r["mpc_gain_eur_day"], 3),
                        "Annual Gain (EUR/yr)": round(r["annual_gain_eur_yr"], 1),
                        "Wilcoxon p": f"{r['stats_mpc_vs_24h']['wilcoxon_p']:.2e}",
                    }
                    for r in mpc["runs"]
                ],
                use_container_width=True,
            )

            traj = mpc.get("seed0_trajectories", {})
            if "oracle_48h_soc_end" in traj:
                fig_m, ax_m = plt.subplots(figsize=(10, 3.6))
                n_plot = min(90, len(traj["oracle_48h_soc_end"]))
                x = np.arange(n_plot)
                ax_m.plot(x, traj["oracle_48h_soc_end"][:n_plot], "k-", lw=1.6, label="Oracle 48h MPC")
                if "GRU_H48_g1.00_soc_end" in traj:
                    ax_m.plot(
                        x,
                        traj["GRU_H48_g1.00_soc_end"][:n_plot],
                        "-",
                        color="#d62728",
                        lw=1.5,
                        label="GRU Bilevel 48h MPC",
                    )
                if "DLinear_H48_g1.00_soc_end" in traj:
                    ax_m.plot(
                        x,
                        traj["DLinear_H48_g1.00_soc_end"][:n_plot],
                        "--",
                        color="#1f77b4",
                        lw=1.5,
                        label="DLinear Bilevel 48h MPC",
                    )
                ax_m.axhline(0.5, color="gray", ls=":", label="24h Decoupled Midnight Reset (0.5)")
                ax_m.set_title("Midnight State-of-Charge Carry-Over (First 90 Test Days of 2019)")
                ax_m.set_xlabel("Test Day Index")
                ax_m.set_ylabel("End-of-Day SoC")
                ax_m.legend(loc="upper right", ncol=2, frameon=False)
                ax_m.grid(alpha=0.25)
                fig_m.tight_layout()
                st.pyplot(fig_m)
                plt.close(fig_m)

    with tab3:
        if "bench_qp_solvers.json" in bundle:
            b = bundle["bench_qp_solvers.json"]
            st.subheader("Differentiable QP Solver Speedup (B=64, 14 Batches/Epoch)")
            st.dataframe(
                [
                    {
                        "Backend": label,
                        "Forward (s)": round(b[k]["fwd_epoch_s_mean"], 3),
                        "Backward (s)": round(b[k]["bwd_epoch_s_mean"], 3),
                        "Total Epoch (s)": round(b[k]["total_epoch_s_mean"], 3),
                        "Batch Latency (ms)": round(b[k]["total_batch_ms_mean"], 1),
                    }
                    for label, k in [
                        ("OSQP-KKT (Ours)", "osqp_kkt"),
                        ("qpth (OptNet CPU)", "qpth_cpu"),
                        ("qpth (OptNet CUDA)", "qpth_cuda"),
                        ("Naive CVXPY (OSQP)", "cvxpy_naive"),
                    ]
                ],
                use_container_width=True,
            )

        if "exp_multimarket.json" in bundle:
            mm = bundle["exp_multimarket.json"]
            st.subheader("Multi-Market Scaling (DE + DK_1 + DK_2) & Zero-Shot OOD Transfer")
            st.dataframe(
                [
                    {
                        "Regime": r["regime"],
                        "Arch": r["arch"],
                        "Gamma": r["gamma"],
                        "Eval Market": r["eval_market"],
                        "RMSE (EUR/MWh)": round(r["test_rmse_mean"], 2),
                        "Regret (EUR/d)": round(r["test_regret_mean"], 3),
                        "Oracle Capture (%)": round(r["oracle_capture_mean"], 2),
                    }
                    for r in mm["runs"]
                ],
                use_container_width=True,
            )


if __name__ == "__main__":
    main()

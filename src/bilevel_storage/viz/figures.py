"""Publication-grade figure generation for bilevel energy storage benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_p, png_p]


def plot_architecture_diagram(out_dir: Path) -> list[Path]:
    """Render an end-to-end bilevel forecasting + OSQP-KKT + 48h MPC system diagram."""
    fig, ax = plt.subplots(figsize=(11.2, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
    ) -> None:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 2.6,
            title,
            ha="center",
            va="top",
            fontweight="bold",
            fontsize=9.5,
            color="#1a1a1a",
        )
        ax.text(
            x + w / 2,
            y + (h - 3.6) / 2 + 0.4,
            body,
            ha="center",
            va="center",
            fontsize=8.0,
            color="#333333",
            linespacing=1.28,
        )

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        color: str = "#2c3e50",
        rad: float = 0.0,
        ls: str = "-",
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.45,head_length=0.7",
                color=color,
                lw=1.7,
                linestyle=ls,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            off_y = 1.6 if rad == 0 else (-2.6 if rad > 0 else 2.6)
            ax.text(
                mx,
                my + off_y,
                label,
                ha="center",
                va="center",
                fontsize=7.8,
                color=color,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            )

    box(
        2,
        16,
        19,
        17,
        "Causal Features",
        "Past $L$ hours ($24$–$168$h):\nPrice, Load, Wind, Solar\n"
        "+ Cyclical Calendar ($\\sin/\\cos$)\nMarkets: DE, DK1, DK2",
        "#eef4ff",
        "#2b5c9e",
    )
    box(
        26,
        16,
        20,
        17,
        r"Forecaster $f_\theta$",
        "MLP, GRU, LSTM,\nGRU+Attention,\nDLinear, CausalPatch\n"
        "Outputs $\\hat{p} \\in \\mathbb{R}^H$ ($H$=24/48)",
        "#e8f6ef",
        "#1d7a52",
    )
    box(
        51,
        16,
        22,
        17,
        "Differentiable QP Layer",
        "Pre-factorized OSQP Solver\n$\\min_u\\; \\frac{1}{2}u^\\top Q u + \\hat{p}^\\top u$\n"
        "s.t. $|u| \\leq u_{\\max},\\; 0 \\leq s \\leq s_{\\max}$\nExact KKT Active-Set Solve",
        "#fff4e5",
        "#c86d10",
    )
    box(
        78,
        16,
        20,
        17,
        "Task Loss & MPC",
        "Hybrid Loss:\n$(1-\\gamma)\\,\\mathrm{MSE} + \\gamma\\,\\mathrm{Regret}$\n"
        "Eval: Decoupled 24h OR\n48h Rolling-Horizon MPC",
        "#fdecec",
        "#b52b2b",
    )

    arrow(21.7, 24.5, 25.3, 24.5, r"$x_{t-L:t}$")
    arrow(46.7, 24.5, 50.3, 24.5, r"$\hat{p}$")
    arrow(73.7, 24.5, 77.3, 24.5, r"$u^*(\hat{p})$")

    # Backward gradient path
    ax.annotate(
        "",
        xy=(36, 15.2),
        xytext=(88, 15.2),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.45,head_length=0.7",
            color="#8e24aa",
            lw=1.7,
            linestyle="--",
            connectionstyle="arc3,rad=-0.22",
        ),
    )
    ax.text(
        62,
        6.1,
        (
            r"End-to-End Backward Pass:   $\frac{\partial J}{\partial \theta} \;=\; "
            r"\left(\frac{\partial J}{\partial u^*}\right)"
            r"\left(\frac{\partial u^*}{\partial \hat{p}}\right)_{\mathrm{KKT}}"
            r"\left(\frac{\partial \hat{p}}{\partial \theta}\right)$"
        ),
        ha="center",
        va="center",
        fontsize=9.2,
        color="#6a1b9a",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8eefc", edgecolor="#ba68c8", lw=1.0),
    )

    # Top MPC carry-over feedback loop
    ax.annotate(
        "",
        xy=(62, 33.8),
        xytext=(88, 33.8),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.42,head_length=0.65",
            color="#1565c0",
            lw=1.4,
            linestyle=":",
            connectionstyle="arc3,rad=0.18",
        ),
    )
    ax.text(
        75,
        39.2,
        r"Rolling-Horizon State Carry-Over: execute $u^*_{0:24}$, update $s_{0,d+1} = s_{24}$",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#1565c0",
        fontweight="bold",
    )

    ax.set_title("End-to-End Bilevel Decision-Focused Forecasting & Rolling-Horizon Storage Control", pad=6)
    return _save_fig(fig, out_dir, "architecture_diagram")


def plot_solver_benchmark(results_dir: Path, out_dir: Path) -> list[Path]:
    """Plot OSQP-KKT vs qpth CPU/CUDA and naive CVXPY forward+backward epoch timing."""
    bench = _load_json(results_dir / "bench_qp_solvers.json")
    labels = ["OSQP-KKT\n(Ours)", "qpth\n(OptNet CPU)", "qpth\n(OptNet CUDA)", "Naive CVXPY\n(No Prefactor)"]
    keys = ["osqp_kkt", "qpth_cpu", "qpth_cuda", "cvxpy_naive"]
    fwd = np.array([bench[k]["fwd_epoch_s_mean"] for k in keys])
    bwd = np.array([bench[k]["bwd_epoch_s_mean"] for k in keys])
    tot = np.array([bench[k]["total_epoch_s_mean"] for k in keys])
    std = np.array([bench[k]["total_epoch_s_std"] for k in keys])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(labels))
    w = 0.56
    ax1.bar(x, fwd, width=w, color="#2b5c9e", label="Forward QP Solve")
    ax1.bar(x, bwd, width=w, bottom=fwd, color="#e67e22", yerr=std, capsize=3.5, label="Backward KKT Diff")
    for xi, ti in zip(x, tot, strict=True):
        ax1.text(xi, ti + 0.08, f"{ti:.3f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Wall-Clock Time per Epoch (s)")
    ax1.set_ylim(0, tot.max() * 1.22)
    ax1.set_title("Epoch Runtime (B=64, 14 Batches = 896 Samples)")
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    speedups = [1.0, tot[1] / tot[0], tot[2] / tot[0], tot[3] / tot[0]]
    colors = ["#1d7a52", "#5c768d", "#455a64", "#8d6e63"]
    bars = ax2.barh(x[::-1], speedups[::-1], height=0.52, color=colors[::-1])
    batch_ms = [bench[k]["total_batch_ms_mean"] for k in keys][::-1]
    for bar, sp_val, b_ms in zip(bars, speedups[::-1], batch_ms, strict=True):
        lbl_txt = (
            f"{sp_val:.2f}x slower ({b_ms:.1f} ms/b)"
            if sp_val > 1.01
            else f"1.00x baseline ({b_ms:.1f} ms/b)"
        )
        ax2.text(sp_val + 0.14, bar.get_y() + bar.get_height() / 2, lbl_txt, va="center", fontsize=8.2)
    ax2.set_yticks(x[::-1])
    ax2.set_yticklabels([lbl.replace("\n", " ") for lbl in labels[::-1]])
    ax2.set_xlabel("Relative Epoch Slowdown vs. OSQP-KKT")
    ax2.set_xlim(0, max(speedups) * 1.48)
    ax2.set_title("Differentiable QP Layer Speedup & Numerical Fidelity")
    ax2.grid(axis="x", alpha=0.25)

    ag = bench["agreement_vs_qpth"]
    ax2.text(
        0.97,
        0.10,
        (
            f"Exact vs qpth (float64):\n"
            f"max |\u0394u| = {ag['max_u_diff']:.2e}\n"
            f"Frob. rel \u0394\u2207p = {ag['frobenius_rel_grad_diff']:.2e}"
        ),
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f8fb", edgecolor="#90a4ae"),
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_solver_benchmark")


def plot_bilevel_all_models(results_dir: Path, out_dir: Path) -> list[Path]:
    """Unified 6-architecture bilevel Regret curve and RMSE-Regret Pareto trade-off on Germany."""
    e2 = _load_json(results_dir / "exp2_bilevel.json")
    em = _load_json(results_dir / "exp_modern_models.json")
    bl = _load_json(results_dir / "baselines.json")
    all_runs = e2["runs"] + em["bilevel_runs"]

    archs = ["MLP", "GRU", "LSTM", "GRUAttn", "DLinear", "CausalPatchTransformer"]
    display = {
        "MLP": "MLP (L=24)",
        "GRU": "GRU (L=24)",
        "LSTM": "LSTM (L=24)",
        "GRUAttn": "GRU+Attn (L=72)",
        "DLinear": "DLinear (L=168)",
        "CausalPatchTransformer": "CausalPatchTrans (L=24)",
    }
    colors = {
        "MLP": "#1f77b4",
        "GRU": "#d62728",
        "LSTM": "#9467bd",
        "GRUAttn": "#ff7f0e",
        "DLinear": "#2ca02c",
        "CausalPatchTransformer": "#17becf",
    }
    gammas = [0.0, 0.25, 0.5, 0.75, 1.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for arch in archs:
        means, stds = [], []
        rmses = []
        for g in gammas:
            sub = [r for r in all_runs if r["arch"] == arch and abs(r["gamma"] - g) < 1e-6]
            means.append(float(np.mean([r["test"]["regret"] for r in sub])))
            stds.append(float(np.std([r["test"]["regret"] for r in sub])))
            rmses.append(float(np.mean([r["test"]["rmse"] for r in sub])))
        ax1.errorbar(
            gammas,
            means,
            yerr=stds,
            marker="o",
            lw=1.9,
            capsize=3,
            color=colors[arch],
            label=display[arch],
        )

        # Pareto arrows from gamma=0 to gamma=0.75 (balanced) and 1.0
        ax2.plot(rmses[:4], means[:4], marker="o", lw=1.9, color=colors[arch], label=display[arch])
        ax2.scatter([rmses[0]], [means[0]], marker="s", s=55, color=colors[arch], zorder=5)
        ax2.scatter(
            [rmses[3]],
            [means[3]],
            marker="*",
            s=110,
            color=colors[arch],
            edgecolor="black",
            linewidth=0.5,
            zorder=6,
        )

    wk_reg = bl["persist_weekly"]["test"]["regret"]
    ax1.axhline(wk_reg, color="#555555", ls="--", lw=1.3, label=f"Weekly Persist ({wk_reg:.2f})")
    ax1.set_xlabel("Bilevel Task-Loss Weight (\u03b3)")
    ax1.set_ylabel("Test Decision Regret (EUR/day)")
    ax1.set_xticks(gammas)
    ax1.set_title("Regret Reduction Across All 6 Architectures (5 Seeds)")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.9)
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Test Forecast RMSE (EUR/MWh)")
    ax2.set_ylabel("Test Decision Regret (EUR/day)")
    ax2.set_title("Accuracy–Decision Pareto Front (\u25a0 \u03b3=0.00 \u2192 \u2605 \u03b3=0.75)")
    ax2.grid(alpha=0.25)
    ax2.text(
        0.03,
        0.96,
        "Square = Pure MSE (\u03b3=0)\nStar = Balanced Bilevel (\u03b3=0.75)\nLower-left = Better",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fafafa", edgecolor="#cccccc"),
    )

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_bilevel_all_models")


def plot_rolling_mpc_48h(results_dir: Path, out_dir: Path) -> list[Path]:
    """Plot 48h Rolling-Horizon MPC vs 24h Decoupled profits and midnight SoC carry-over."""
    mpc = _load_json(results_dir / "exp_mpc_48h.json")
    o24 = mpc["oracle"]["decoupled_24h_mean_profit"]
    o48 = mpc["oracle"]["rolling_48h_mean_profit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    configs = [
        ("Oracle\nBounds", o24, o48),
        ("GRU\n(\u03b3=0.00)", None, None),
        ("GRU\n(\u03b3=1.00)", None, None),
        ("DLinear\n(\u03b3=0.00)", None, None),
        ("DLinear\n(\u03b3=1.00)", None, None),
    ]
    lookup = {(r["arch"], round(r["gamma"], 2)): r for r in mpc["runs"]}
    p24_vals, p48_vals, gains = [], [], []
    for lbl, v24, v48 in configs:
        if v24 is not None and v48 is not None:
            p24_vals.append(v24)
            p48_vals.append(v48)
            gains.append(mpc["oracle"]["rolling_vs_decoupled_pct"])
        else:
            arch = lbl.split("\n")[0]
            g = float(lbl.split("=")[1].rstrip(")"))
            r = lookup[(arch, round(g, 2))]
            p24_vals.append(r["profit_24h_mean"])
            p48_vals.append(r["profit_48h_mpc_mean"])
            gains.append(r["mpc_gain_pct"])

    x = np.arange(len(configs))
    w = 0.36
    ax1.bar(x - w / 2, p24_vals, width=w, color="#607d8b", label="24h Decoupled (Midnight Reset)")
    ax1.bar(x + w / 2, p48_vals, width=w, color="#1d7a52", label="48h Rolling-Horizon MPC")
    for xi, v48, gp in zip(x, p48_vals, gains, strict=True):
        ax1.text(
            xi + w / 2,
            v48 + 0.25,
            f"+{gp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#1b5e20",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in configs])
    ax1.set_ylabel("Mean Realized Profit (EUR/day)")
    ax1.set_ylim(15.0, max(p48_vals) * 1.15)
    ax1.set_title("Operational Profit: 24h Decoupled vs. 48h Rolling MPC")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    traj = mpc["seed0_trajectories"]
    n_plot = min(60, len(traj["oracle_48h_soc_end"]))
    days = np.arange(n_plot)
    ax2.plot(days, traj["oracle_48h_soc_end"][:n_plot], "k-", lw=1.6, alpha=0.85, label="Oracle 48h MPC")
    if "GRU_H48_g1.00_soc_end" in traj:
        ax2.plot(
            days,
            traj["GRU_H48_g1.00_soc_end"][:n_plot],
            "-",
            color="#d62728",
            lw=1.5,
            label="GRU Bilevel 48h MPC",
        )
    if "DLinear_H48_g1.00_soc_end" in traj:
        ax2.plot(
            days,
            traj["DLinear_H48_g1.00_soc_end"][:n_plot],
            "--",
            color="#1f77b4",
            lw=1.5,
            label="DLinear Bilevel 48h MPC",
        )
    ax2.axhline(0.5, color="gray", ls=":", lw=1.3, label="24h Forced Midnight Reset (0.5)")
    ax2.set_ylim(-0.04, 1.04)
    ax2.set_xlabel("2019 Test Day Index (First 60 Days)")
    ax2.set_ylabel("Midnight Carry-Over SoC ($s_{24}$)")
    ax2.set_title("Inter-Day Energy Carry-Over Learned Without Reset")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_rolling_mpc_48h")


def plot_multimarket_ood(results_dir: Path, out_dir: Path) -> list[Path]:
    """Plot Multi-Market 3x scaling and Zero-Shot OOD Regret transfer across DE, DK_1, DK_2."""
    mm = _load_json(results_dir / "exp_multimarket.json")
    lookup = {(r["regime"], r["arch"], round(r["gamma"], 2), r["eval_market"]): r for r in mm["runs"]}
    archs = ["GRU", "LSTM", "StackedLSTM", "DLinear"]
    markets = ["DE", "DK_1", "DK_2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    # Left: Zero-shot OOD vs Pooled 3x Bilevel (g=0.75) for DLinear across 3 markets
    x = np.arange(len(markets))
    w = 0.25
    g_use = 0.75
    arch_focus = "DLinear"
    s_mse = [lookup[("single_DE", arch_focus, 0.0, m)]["test_regret_mean"] for m in markets]
    s_bil = [lookup[("single_DE", arch_focus, g_use, m)]["test_regret_mean"] for m in markets]
    p_bil = [lookup[("pooled_3x", arch_focus, g_use, m)]["test_regret_mean"] for m in markets]

    ax1.bar(x - w, s_mse, width=w, color="#78909c", label="Single-DE MSE (\u03b3=0.00)")
    ax1.bar(x, s_bil, width=w, color="#e67e22", label=f"Zero-Shot Single-DE Bilevel (\u03b3={g_use})")
    ax1.bar(
        x + w, p_bil, width=w, color="#1d7a52", label=f"Pooled 3\u00d7 (DE+DK1+DK2) Bilevel (\u03b3={g_use})"
    )
    for xi, v0, vs, vp in zip(x, s_mse, s_bil, p_bil, strict=True):
        ax1.text(
            xi,
            vs + 0.08,
            f"{100 * (vs - v0) / v0:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#b35900",
            fontweight="bold",
        )
        ax1.text(
            xi + w,
            vp + 0.08,
            f"{100 * (vp - v0) / v0:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#1b5e20",
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [
            "Germany (DE\nIn-Domain)",
            "West Denmark (DK1\nOOD Zero-Shot)",
            "East Denmark (DK2\nOOD Zero-Shot)",
        ]
    )
    ax1.set_ylabel("DLinear Test Regret (EUR/day)")
    ax1.set_ylim(0, max(s_mse) * 1.33)
    ax1.set_title("Zero-Shot Cross-Market Transfer & 3\u00d7 Pooled Scaling (DLinear)")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Right: Average cross-market Regret (mean over DE, DK_1, DK_2) across all 4 architectures
    xa = np.arange(len(archs))
    s0_all = [np.mean([lookup[("single_DE", a, 0.0, m)]["test_regret_mean"] for m in markets]) for a in archs]
    sb_all = [
        np.mean([lookup[("single_DE", a, g_use, m)]["test_regret_mean"] for m in markets]) for a in archs
    ]
    pb_all = [
        np.mean([lookup[("pooled_3x", a, g_use, m)]["test_regret_mean"] for m in markets]) for a in archs
    ]

    ax2.bar(xa - w, s0_all, width=w, color="#78909c", label="Single-DE MSE (\u03b3=0.00)")
    ax2.bar(xa, sb_all, width=w, color="#e67e22", label=f"Zero-Shot Single-DE (\u03b3={g_use})")
    ax2.bar(xa + w, pb_all, width=w, color="#1d7a52", label=f"Pooled 3\u00d7 Bilevel (\u03b3={g_use})")
    for xi, v0, vp in zip(xa, s0_all, pb_all, strict=True):
        ax2.text(
            xi + w,
            vp + 0.08,
            f"{100 * (vp - v0) / v0:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#1b5e20",
            fontweight="bold",
        )
    ax2.set_xticks(xa)
    ax2.set_xticklabels(archs)
    ax2.set_ylabel("3-Market Mean Test Regret (EUR/day)")
    ax2.set_ylim(0, max(s0_all) * 1.29)
    ax2.set_title("Mean Regret Across DE, DK1, DK2 by Architecture")
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_multimarket_ood")


def plot_interpretability(results_dir: Path, out_dir: Path) -> list[Path]:
    """Plot KKT gradient focus by hour, GRU+Attention lookback profile, and 2019-04-23 day."""
    e3 = _load_json(results_dir / "exp3_interpretability.json")
    hours = np.arange(24)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # Panel A: Hourly KKT normalized gradient share vs uniform MSE
    g_kkt = 100.0 * np.array(e3["hourly_grad_regret_norm"])
    g_mse = 100.0 * np.array(e3["hourly_grad_mse_norm"])
    axes[0].bar(hours, g_kkt, color="#d62728", alpha=0.82, label="KKT Regret Sensitivity (%)")
    axes[0].plot(hours, g_mse, "k--", lw=1.4, label="Uniform MSE (4.17%/h)")
    axes[0].set_xlabel("Hour of Day (UTC)")
    axes[0].set_ylabel("Backpropagated Gradient Share (%)")
    axes[0].set_title("A. KKT Implicit Gradient Focus")
    axes[0].set_xticks([0, 6, 12, 17, 23])
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: GRU+Attention 168h lag profile showing 24h/168h periodicity + 72h MSE vs Bilevel
    w168 = 100.0 * np.array(e3["gruattn_L168_attention_mse"]["lag_1_to_L_mean_weight"])
    lags = np.arange(1, len(w168) + 1)
    axes[1].plot(lags, w168, color="#1f77b4", lw=1.8, label="GRU+Attn (L=168h) Attention Weight")
    for k_h in [24, 48, 72, 96, 120, 144, 168]:
        axes[1].axvline(k_h, color="#cccccc", ls="--", lw=0.9)
        axes[1].scatter([k_h], [w168[k_h - 1]], color="#d62728", s=26, zorder=5)
    axes[1].set_xlim(1, 168)
    axes[1].set_ylim(0.50, 0.80)
    axes[1].set_xticks([24, 48, 72, 96, 120, 144, 168])
    axes[1].set_ylabel("Mean Attention Weight (%)")
    axes[1].set_xlabel("Historical Lag Before Forecast Midnight (Hours)")
    axes[1].set_title("B. Diurnal & Weekly Attention Peaks")
    b_mse = e3["gruattn_bestL_attention_mse"]["lookback_day_pct"]
    b_bil = e3["gruattn_bestL_attention_bilevel"]["lookback_day_pct"]
    axes[1].text(
        0.96,
        0.96,
        (
            f"L=72h Mass (MSE \u2192 Bilevel):\n"
            f"d-1: {b_mse['d-1']:.1f}% \u2192 {b_bil['d-1']:.1f}%\n"
            f"d-2: {b_mse['d-2']:.1f}% \u2192 {b_bil['d-2']:.1f}%\n"
            f"d-3: {b_mse['d-3']:.1f}% \u2192 {b_bil['d-3']:.1f}%"
        ),
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff9f2", edgecolor="#ffb74d"),
    )
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Volatile negative-price day 2019-04-23 SoC trajectory
    ex = [x for x in e3["representative_days"] if x["date"] == "2019-04-23"][0]
    ax_p = axes[2].twinx()
    l1, = ax_p.plot(hours, ex["p_true"], color="#aaaaaa", lw=1.4, ls=":", label="True Price (right)")
    ax_p.set_ylabel("Price (EUR/MWh)", color="#666666", fontsize=8.5)
    ax_p.tick_params(axis="y", colors="#666666", labelsize=7.5)

    l2, = axes[2].plot(hours, ex["soc_oracle"], "g-", lw=1.9, label=f"Oracle ({ex['profit_oracle']:.1f} EUR)")
    l3, = axes[2].plot(
        hours, ex["soc_mse"], "--", color="#1f77b4", lw=1.7, label=f"MSE ({ex['profit_mse']:.1f} EUR)"
    )
    l4, = axes[2].plot(
        hours,
        ex["soc_bilevel"],
        "-",
        color="#d62728",
        lw=2.0,
        label=f"Bilevel ({ex['profit_bilevel']:.1f} EUR)",
    )
    axes[2].set_ylim(-0.04, 1.08)
    axes[2].set_xlabel("Hour of Day (UTC)")
    axes[2].set_ylabel("Battery State of Charge")
    axes[2].set_title("C. Spring Negative-Price Day (2019-04-23)")
    axes[2].set_xticks([0, 6, 12, 18, 23])
    axes[2].legend(handles=[l2, l3, l4, l1], loc="lower left", fontsize=7.1, frameon=True, framealpha=0.9)
    axes[2].grid(alpha=0.2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_interpretability")


def plot_market_conditioning(results_dir: Path, out_dir: Path) -> list[Path]:
    """Plot Market Conditioning (RevIN & MarketFiLM) pooling recovery and zero-shot OOD gains."""
    ee = _load_json(results_dir / "exp_market_conditioning.json")
    mm = _load_json(results_dir / "exp_multimarket.json")

    lk_e = {(r["regime"], r["arch"], round(r["gamma"], 2), r["eval_market"]): r for r in ee["runs"]}
    lk_d = {(r["regime"], r["arch"], round(r["gamma"], 2), r["eval_market"]): r for r in mm["runs"]}

    def get_reg(regime: str, arch: str, gamma: float, market: str) -> float:
        key = (regime, arch, round(gamma, 2), market)
        if key in lk_e:
            return float(lk_e[key]["test_regret_mean"])
        d_reg = {"single_DE_naive": "single_DE", "pooled_3x_naive": "pooled_3x"}.get(regime, regime)
        return float(lk_d[(d_reg, arch, round(gamma, 2), market)]["test_regret_mean"])

    archs = ["GRU", "StackedLSTM", "CausalPatchTransformer"]
    arch_lbl = ["GRU (L=24)", "StackedLSTM (L=72)", "CausalPatch (L=24)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    # Panel A: Germany (DE) In-Domain Dilution Recovery at gamma=1.00
    x = np.arange(len(archs))
    w = 0.19
    s_naive = [get_reg("single_DE_naive", a, 1.0, "DE") for a in archs]
    p_naive = [get_reg("pooled_3x_naive", a, 1.0, "DE") for a in archs]
    p_revin = [get_reg("pooled_3x_revin", a, 1.0, "DE") for a in archs]
    p_rf = [get_reg("pooled_3x_revin_film", a, 1.0, "DE") for a in archs]

    ax1.bar(x - 1.5 * w, s_naive, width=w, color="#78909c", label="Single-DE Naive")
    ax1.bar(x - 0.5 * w, p_naive, width=w, color="#e74c3c", label="Pooled 3\u00d7 Naive (Dilution)")
    ax1.bar(x + 0.5 * w, p_revin, width=w, color="#f39c12", label="Pooled 3\u00d7 + RevIN")
    ax1.bar(x + 1.5 * w, p_rf, width=w, color="#1d7a52", label="Pooled 3\u00d7 + RevIN + FiLM")

    for xi, vn, vrf in zip(x, p_naive, p_rf, strict=True):
        ax1.text(
            xi + 1.5 * w,
            vrf + 0.04,
            f"{100 * (vrf - vn) / vn:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#1b5e20",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(arch_lbl)
    ax1.set_ylabel("Germany (DE) Test Regret (EUR/day)")
    ax1.set_ylim(2.8, max(p_naive) + 0.45)
    ax1.set_title("Eliminating Cross-Market Dilution on Germany (\u03b3=1.00)")
    ax1.legend(loc="upper right", fontsize=7.4, ncol=2, frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Zero-Shot OOD Transfer Mean Danish Regret (DK1 & DK2)
    g_zs = 0.75
    dk1_n = [get_reg("single_DE_naive", a, g_zs, "DK_1") for a in archs]
    dk1_r = [get_reg("single_DE_revin", a, g_zs, "DK_1") for a in archs]
    dk2_n = [get_reg("single_DE_naive", a, g_zs, "DK_2") for a in archs]
    dk2_r = [get_reg("single_DE_revin", a, g_zs, "DK_2") for a in archs]

    ax2.bar(x - 1.5 * w, dk1_n, width=w, color="#90a4ae", label="DK1 Zero-Shot Naive")
    ax2.bar(x - 0.5 * w, dk1_r, width=w, color="#1976d2", label="DK1 Zero-Shot + RevIN")
    ax2.bar(
        x + 0.5 * w,
        dk2_n,
        width=w,
        color="#b0bec5",
        hatch="//",
        edgecolor="#546e7a",
        label="DK2 Zero-Shot Naive",
    )
    ax2.bar(x + 1.5 * w, dk2_r, width=w, color="#00897b", label="DK2 Zero-Shot + RevIN")

    for xi, d1n, d1r, d2n, d2r in zip(x, dk1_n, dk1_r, dk2_n, dk2_r, strict=True):
        ax2.text(
            xi - 0.5 * w,
            d1r + 0.04,
            f"{100 * (d1r - d1n) / d1n:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#0d47a1",
        )
        ax2.text(
            xi + 1.5 * w,
            d2r + 0.04,
            f"{100 * (d2r - d2n) / d2n:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#004d40",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(arch_lbl)
    ax2.set_ylabel("Zero-Shot OOD Test Regret (EUR/day)")
    ax2.set_ylim(2.8, max(dk1_n + dk2_n) + 0.55)
    ax2.set_title("Zero-Shot Cross-Border Transfer to Denmark (\u03b3=0.75)")
    ax2.legend(loc="upper left", fontsize=7.4, ncol=2, frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_market_conditioning")


def plot_nwp_exogenous(results_dir: Path, out_dir: Path) -> list[Path]:
    """Plot Exogenous NWP + TSO load feature ablation and 48h MPC Oracle capture scaling."""
    ef = _load_json(results_dir / "exp_nwp_exogenous.json")
    e2 = _load_json(results_dir / "exp2_bilevel.json")
    em = _load_json(results_dir / "exp_modern_models.json")
    mpc = _load_json(results_dir / "exp_mpc_48h.json")

    runs_24 = ef["runs_24h"]
    runs_de = e2["runs"] + em["bilevel_runs"]

    def mean_24_exo(mode: str, arch: str, g: float) -> float:
        sub = [
            r
            for r in runs_24
            if r["feature_mode"] == mode and r["arch"] == arch and abs(r["gamma"] - g) < 1e-6
        ]
        return float(np.mean([r["test"]["regret"] for r in sub]))

    def mean_24_causal(arch: str, g: float) -> float:
        sub = [r for r in runs_de if r["arch"] == arch and abs(r["gamma"] - g) < 1e-6]
        return float(np.mean([r["test"]["regret"] for r in sub]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.35))

    # Panel A: 24h Feature Ablation & Cross-Model Exogenous Impact (MSE vs Bilevel g=0.75)
    labels = [
        "GRU\nCausal",
        "GRU\n+Load",
        "GRU\n+Weather",
        "GRU\n+Full NWP",
        "DLinear\n+Full NWP",
        "CausalPatch\n+Full NWP",
    ]
    mse_vals = [
        mean_24_causal("GRU", 0.0),
        mean_24_exo("load_only", "GRU", 0.0),
        mean_24_exo("weather_only", "GRU", 0.0),
        mean_24_exo("full", "GRU", 0.0),
        mean_24_exo("full", "DLinear", 0.0),
        mean_24_exo("full", "CausalPatchTransformer", 0.0),
    ]
    bil_vals = [
        mean_24_causal("GRU", 0.75),
        mean_24_exo("load_only", "GRU", 0.75),
        mean_24_exo("weather_only", "GRU", 0.75),
        mean_24_exo("full", "GRU", 0.75),
        mean_24_exo("full", "DLinear", 0.75),
        mean_24_exo("full", "CausalPatchTransformer", 0.75),
    ]
    x = np.arange(len(labels))
    w = 0.35
    ax1.bar(x - w / 2, mse_vals, width=w, color="#78909c", label="Two-Stage MSE (\u03b3=0.00)")
    ax1.bar(x + w / 2, bil_vals, width=w, color="#1d7a52", label="Balanced Bilevel (\u03b3=0.75)")
    for xi, _v0, v1 in zip(x, mse_vals, bil_vals, strict=True):
        ax1.text(
            xi + w / 2,
            v1 + 0.05,
            f"{v1:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1b5e20",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("24h Test Regret (EUR/day)")
    ax1.set_ylim(0, max(mse_vals) * 1.18)
    ax1.set_title("Exogenous Feature Ablation & Bilevel Uplift (24h)")
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Profit Progression Toward 24h & 48h Oracle Ceilings (GRU Benchmark)
    lk_mpc_c = {(r["arch"], round(r["gamma"], 2)): r for r in mpc["runs"]}
    lk_mpc_n = {(r["arch"], round(r["gamma"], 2)): r for r in ef["runs_48h_mpc"]}

    def mean_24_profit_causal(arch: str, g: float) -> float:
        sub = [r for r in runs_de if r["arch"] == arch and abs(r["gamma"] - g) < 1e-6]
        return float(np.mean([r["test"]["profit"] for r in sub]))

    def mean_24_profit_exo(arch: str, g: float) -> float:
        sub = [
            r
            for r in runs_24
            if r["feature_mode"] == "full" and r["arch"] == arch and abs(r["gamma"] - g) < 1e-6
        ]
        return float(np.mean([r["test"]["profit"] for r in sub]))

    stages = [
        "GRU 24h\nCausal MSE",
        "GRU 24h\nCausal Bil.",
        "GRU 24h\nNWP Bil.",
        "GRU 48h MPC\nCausal Bil.",
        "GRU 48h MPC\nNWP Bil.",
        "DLinear 48h MPC\nNWP Bil.",
    ]
    profits = [
        mean_24_profit_causal("GRU", 0.0),
        mean_24_profit_causal("GRU", 1.0),
        mean_24_profit_exo("GRU", 1.0),
        float(lk_mpc_c[("GRU", 1.0)]["profit_48h_mpc_mean"]),
        float(lk_mpc_n[("GRU", 1.0)]["profit_48h_mpc_mean"]),
        float(lk_mpc_n[("DLinear", 1.0)]["profit_48h_mpc_mean"]),
    ]
    ora24 = float(ef["oracle_24h_profit"])
    ora48 = float(ef["oracle_48h_profit"])
    stage_colors = ["#78909c", "#5c768d", "#2b5c9e", "#e67e22", "#1d7a52", "#00695c"]
    xs = np.arange(len(stages))
    bars = ax2.bar(xs, profits, width=0.56, color=stage_colors)
    ax2.axhline(ora24, color="#37474f", ls="--", lw=1.3, label=f"24h Oracle ({ora24:.2f} EUR/d)")
    ax2.axhline(ora48, color="#8e24aa", ls=":", lw=1.5, label=f"48h Oracle ({ora48:.2f} EUR/d)")
    for b, pf in zip(bars, profits, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            pf + 0.16,
            f"{pf:.2f}\n({100.0 * pf / ora24:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=7.5)
    ax2.set_ylabel("Mean Realized Profit (EUR/day)")
    ax2.set_ylim(16.0, ora48 * 1.11)
    ax2.set_title("Cumulative Operational Gain: Bilevel + 48h MPC + NWP")
    ax2.legend(loc="lower right", fontsize=7.7, frameon=True, framealpha=0.94)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_nwp_exogenous")


def generate_all_figures(results_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all PDF+PNG publication figures from saved experiment results."""
    generated: list[Path] = []
    generated.extend(plot_architecture_diagram(out_dir))
    generated.extend(plot_solver_benchmark(results_dir, out_dir))
    generated.extend(plot_bilevel_all_models(results_dir, out_dir))
    generated.extend(plot_rolling_mpc_48h(results_dir, out_dir))
    generated.extend(plot_multimarket_ood(results_dir, out_dir))
    generated.extend(plot_interpretability(results_dir, out_dir))
    if (results_dir / "exp_market_conditioning.json").exists():
        generated.extend(plot_market_conditioning(results_dir, out_dir))
    if (results_dir / "exp_nwp_exogenous.json").exists():
        generated.extend(plot_nwp_exogenous(results_dir, out_dir))
    return generated


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    out = generate_all_figures(repo_root / "results", repo_root / "assets")
    print(f"Generated {len(out)} figure files in {repo_root / 'assets'}")


if __name__ == "__main__":
    main()

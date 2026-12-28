"""Two-stage MSE and end-to-end bilevel training loops with paired statistical testing."""

from __future__ import annotations

import gc
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bilevel_storage.models.conditioning import ConditionedForecaster
from bilevel_storage.models.exogenous import ExogenousFusionForecaster
from bilevel_storage.models.factory import build_model, count_parameters
from bilevel_storage.optimization.qp_layer import (
    BatteryQPSolver,
    battery_cost_numpy,
    battery_cost_torch,
    battery_qp_solve,
)


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def predict_prices(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    price_mean: float,
    price_std: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run forward pass across a DataLoader and return scaled & EUR/MWh predictions + targets."""
    model.eval()
    preds_s, tgts_s, tgts_raw, ocosts = [], [], [], []
    for batch in loader:
        xb, yb, pb = batch[0].to(device), batch[1], batch[2]
        oc = batch[3] if len(batch) > 3 else None
        out = model(xb)
        preds_s.append(out.detach().cpu().numpy())
        tgts_s.append(yb.numpy())
        tgts_raw.append(pb.numpy())
        if oc is not None:
            ocosts.append(oc.numpy())

    y_hat_s = np.concatenate(preds_s, axis=0)
    y_true_s = np.concatenate(tgts_s, axis=0)
    p_true = np.concatenate(tgts_raw, axis=0).astype(np.float64)
    p_hat = (y_hat_s * price_std + price_mean).astype(np.float64)
    oc_arr = np.concatenate(ocosts, axis=0).astype(np.float64) if ocosts else np.zeros(len(p_true))
    return y_hat_s, y_true_s, p_hat, p_true, oc_arr  # type: ignore[return-value]


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    price_mean: float,
    price_std: float,
    solver: BatteryQPSolver,
    device: torch.device,
    oracle_costs_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute RMSE, MAE, MSE(scaled), Regret, profit, Oracle capture, and daily regret vector."""
    model.eval()
    preds_s, tgts_s, tgts_raw, ocosts = [], [], [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        xb, yb, pb = batch[0].to(device), batch[1], batch[2]
        oc = batch[3] if len(batch) > 3 else None
        out = model(xb)
        preds_s.append(out.detach().cpu().numpy())
        tgts_s.append(yb.numpy())
        tgts_raw.append(pb.numpy())
        if oc is not None:
            ocosts.append(oc.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - t0) * 1000.0

    y_hat_s = np.concatenate(preds_s, axis=0)
    y_true_s = np.concatenate(tgts_s, axis=0)
    p_true = np.concatenate(tgts_raw, axis=0).astype(np.float64)
    p_hat = (y_hat_s * price_std + price_mean).astype(np.float64)
    oc_arr = (
        oracle_costs_override
        if oracle_costs_override is not None
        else np.concatenate(ocosts, axis=0).astype(np.float64)
    )

    mse_scaled = float(np.mean((y_hat_s - y_true_s) ** 2))
    rmse = float(np.sqrt(np.mean((p_hat - p_true) ** 2)))
    mae = float(np.mean(np.abs(p_hat - p_true)))

    u_hat, _, _, _ = solver.solve_batch(p_hat)
    cost_hat = battery_cost_numpy(u_hat, p_true, solver)
    daily_regret = cost_hat - oc_arr
    regret = float(np.mean(daily_regret))
    profit = float(np.mean(-cost_hat))
    oracle_profit = float(np.mean(-oc_arr))
    oracle_capture = float(100.0 * profit / oracle_profit) if abs(oracle_profit) > 1e-8 else 0.0

    return {
        "mse_scaled": mse_scaled,
        "rmse": rmse,
        "mae": mae,
        "regret": regret,
        "profit": profit,
        "oracle_profit": oracle_profit,
        "oracle_capture_pct": oracle_capture,
        "inference_ms": float(inference_ms),
        "daily_regret": daily_regret,
    }


def _strip_daily_arrays(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "daily_regret"}


def train_mse_model(
    arch_name: str,
    seq_len: int,
    n_features: int,
    hidden_dim: int,
    loaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]],
    price_mean: float,
    price_std: float,
    solver: BatteryQPSolver,
    device: torch.device,
    horizon: int = 24,
    dropout: float = 0.1,
    seed: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 120,
    patience: int = 15,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a strictly causal forecaster using two-stage scaled MSE loss."""
    set_seed(seed)
    model = build_model(
        arch_name,
        seq_len,
        n_features,
        hidden_dim=hidden_dim,
        horizon=horizon,
        dropout=dropout,
    ).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    wait = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    epoch_run = 0
    for epoch in range(1, max_epochs + 1):
        epoch_run = epoch
        model.train()
        for batch in loaders["train"]:
            xb, yb = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.inference_mode():
            for batch in loaders["val"]:
                xb, yb = batch[0].to(device), batch[1].to(device)
                val_losses.append(F.mse_loss(model(xb), yb).item() * len(xb))
        val_loss = float(sum(val_losses) / len(loaders["val"].dataset))  # type: ignore[arg-type]
        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    )

    assert best_state is not None
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)

    val_metrics = evaluate_model(model, loaders["val"], price_mean, price_std, solver, device)
    test_metrics = evaluate_model(model, loaders["test"], price_mean, price_std, solver, device)

    res = {
        "arch": arch_name,
        "seq_len": seq_len,
        "horizon": horizon,
        "hidden_dim": hidden_dim,
        "gamma": 0.0,
        "seed": seed,
        "n_params": n_params,
        "epochs_run": epoch_run,
        "best_epoch": best_epoch,
        "train_time_s": float(train_time_s),
        "peak_vram_mb": peak_vram_mb,
        "val": _strip_daily_arrays(val_metrics),
        "test": _strip_daily_arrays(test_metrics),
        "test_daily_regret": test_metrics["daily_regret"],
    }

    del model, optimizer, scheduler, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def train_bilevel_model(
    arch_name: str,
    seq_len: int,
    n_features: int,
    hidden_dim: int,
    loaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]],
    price_mean: float,
    price_std: float,
    solver: BatteryQPSolver,
    device: torch.device,
    base_checkpoint_path: str | Path,
    gamma: float,
    sigma_reg: float,
    sigma_mse: float,
    horizon: int = 24,
    dropout: float = 0.1,
    seed: int = 0,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    max_epochs: int = 60,
    patience: int = 12,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fine-tune a warm-started forecaster end-to-end with hybrid normalized Regret+MSE loss."""
    set_seed(seed)
    model = build_model(
        arch_name,
        seq_len,
        n_features,
        hidden_dim=hidden_dim,
        horizon=horizon,
        dropout=dropout,
    ).to(device)
    base_state = torch.load(base_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(base_state)
    n_params = count_parameters(model)

    if gamma == 0.0:
        val_metrics = evaluate_model(model, loaders["val"], price_mean, price_std, solver, device)
        test_metrics = evaluate_model(model, loaders["test"], price_mean, price_std, solver, device)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "arch": arch_name,
            "seq_len": seq_len,
            "horizon": horizon,
            "hidden_dim": hidden_dim,
            "gamma": 0.0,
            "seed": seed,
            "n_params": n_params,
            "epochs_run": 0,
            "best_epoch": 0,
            "train_time_s": 0.0,
            "peak_vram_mb": 0.0,
            "val": _strip_daily_arrays(val_metrics),
            "test": _strip_daily_arrays(test_metrics),
            "test_daily_regret": test_metrics["daily_regret"],
        }

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    best_val_obj = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    wait = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    epoch_run = 0
    for epoch in range(1, max_epochs + 1):
        epoch_run = epoch
        model.train()
        for batch in loaders["train"]:
            xb, yb, pb, ocb = (
                batch[0].to(device),
                batch[1].to(device),
                batch[2].to(device),
                batch[3].to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            y_hat = model(xb)
            p_hat = y_hat * price_std + price_mean
            u_hat = battery_qp_solve(p_hat, solver)
            regret = (battery_cost_torch(u_hat, pb, solver) - ocb).mean()
            mse = F.mse_loss(y_hat, yb)
            loss = gamma * (regret / sigma_reg) + (1.0 - gamma) * (mse / sigma_mse)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_m = evaluate_model(model, loaders["val"], price_mean, price_std, solver, device)
        val_obj = gamma * (val_m["regret"] / sigma_reg) + (1.0 - gamma) * (val_m["mse_scaled"] / sigma_mse)
        scheduler.step(val_obj)

        if val_obj < best_val_obj - 1e-6:
            best_val_obj = val_obj
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    )

    assert best_state is not None
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)

    val_metrics = evaluate_model(model, loaders["val"], price_mean, price_std, solver, device)
    test_metrics = evaluate_model(model, loaders["test"], price_mean, price_std, solver, device)

    res = {
        "arch": arch_name,
        "seq_len": seq_len,
        "horizon": horizon,
        "hidden_dim": hidden_dim,
        "gamma": gamma,
        "seed": seed,
        "n_params": n_params,
        "epochs_run": epoch_run,
        "best_epoch": best_epoch,
        "train_time_s": float(train_time_s),
        "peak_vram_mb": peak_vram_mb,
        "val": _strip_daily_arrays(val_metrics),
        "test": _strip_daily_arrays(test_metrics),
        "test_daily_regret": test_metrics["daily_regret"],
    }

    del model, optimizer, scheduler, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def compute_paired_stats(reg0_daily: np.ndarray, reg_alt_daily: np.ndarray) -> dict[str, float]:
    """Compute one-sided paired Wilcoxon signed-rank and paired t-test statistics."""
    diff = reg0_daily - reg_alt_daily
    w_stat, w_p = st.wilcoxon(diff, alternative="greater")
    t_stat, t_p = st.ttest_rel(reg0_daily, reg_alt_daily, alternative="greater")
    return {
        "mean_diff_eur_day": float(np.mean(diff)),
        "median_diff_eur_day": float(np.median(diff)),
        "days_improved_pct": float(100.0 * np.mean(diff > 0)),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(w_p),
        "ttest_stat": float(t_stat),
        "ttest_p": float(t_p),
    }


def _finalize_eval_metrics(
    y_hat_s: np.ndarray,
    y_true_s: np.ndarray,
    p_hat: np.ndarray,
    p_true: np.ndarray,
    oc_arr: np.ndarray,
    solver: BatteryQPSolver,
    inference_ms: float,
) -> dict[str, Any]:
    mse_scaled = float(np.mean((y_hat_s - y_true_s) ** 2))
    rmse = float(np.sqrt(np.mean((p_hat - p_true) ** 2)))
    mae = float(np.mean(np.abs(p_hat - p_true)))
    u_hat, _, _, _ = solver.solve_batch(p_hat)
    cost_hat = battery_cost_numpy(u_hat, p_true, solver)
    daily_regret = cost_hat - oc_arr
    regret = float(np.mean(daily_regret))
    profit = float(np.mean(-cost_hat))
    oracle_profit = float(np.mean(-oc_arr))
    oracle_capture = float(100.0 * profit / oracle_profit) if abs(oracle_profit) > 1e-8 else 0.0
    return {
        "mse_scaled": mse_scaled,
        "rmse": rmse,
        "mae": mae,
        "regret": regret,
        "profit": profit,
        "oracle_profit": oracle_profit,
        "oracle_capture_pct": oracle_capture,
        "inference_ms": float(inference_ms),
        "daily_regret": daily_regret,
    }


def _build_scale_luts(
    market_scales: dict[int, tuple[float, float]] | None,
    price_mean: float,
    price_std: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not market_scales:
        return (
            torch.tensor([price_mean], dtype=torch.float32, device=device),
            torch.tensor([price_std], dtype=torch.float32, device=device),
        )
    max_id = max(market_scales.keys()) + 1
    means = torch.full((max_id,), price_mean, dtype=torch.float32, device=device)
    stds = torch.full((max_id,), price_std, dtype=torch.float32, device=device)
    for k, (mu, sd) in market_scales.items():
        means[k] = float(mu)
        stds[k] = float(sd)
    return means, stds


@torch.inference_mode()
def evaluate_conditioned_model(
    model: ConditionedForecaster,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    price_mean: float,
    price_std: float,
    solver: BatteryQPSolver,
    device: torch.device,
    market_scales: dict[int, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate a market-conditioned forecaster carrying (X, y_s, p_raw, market_id[, oracle])."""
    model.eval()
    mean_lut, std_lut = _build_scale_luts(market_scales, price_mean, price_std, device)
    preds_s, preds_raw, tgts_s, tgts_raw, ocosts = [], [], [], [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        xb, yb, pb, mb = batch[0].to(device), batch[1], batch[2], batch[3].to(device)
        oc = batch[4] if len(batch) > 4 else None
        out = model(xb, market_id=mb)
        if market_scales:
            m_idx = mb.clamp(max=len(mean_lut) - 1)
            p_raw_batch = out * std_lut[m_idx].unsqueeze(1) + mean_lut[m_idx].unsqueeze(1)
        else:
            p_raw_batch = out * price_std + price_mean
        preds_s.append(out.detach().cpu().numpy())
        preds_raw.append(p_raw_batch.detach().cpu().numpy())
        tgts_s.append(yb.numpy())
        tgts_raw.append(pb.numpy())
        if oc is not None:
            ocosts.append(oc.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - t0) * 1000.0

    y_hat_s = np.concatenate(preds_s, axis=0)
    p_hat = np.concatenate(preds_raw, axis=0).astype(np.float64)
    y_true_s = np.concatenate(tgts_s, axis=0)
    p_true = np.concatenate(tgts_raw, axis=0).astype(np.float64)
    oc_arr = np.concatenate(ocosts, axis=0).astype(np.float64) if ocosts else np.zeros(len(p_true))
    return _finalize_eval_metrics(y_hat_s, y_true_s, p_hat, p_true, oc_arr, solver, inference_ms)


def train_conditioned_model(
    arch_name: str,
    seq_len: int,
    n_features: int,
    hidden_dim: int,
    loaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]],
    price_mean: float,
    price_std: float,
    solver: BatteryQPSolver,
    device: torch.device,
    use_revin: bool = False,
    num_markets: int = 0,
    market_scales: dict[int, tuple[float, float]] | None = None,
    gamma: float = 0.0,
    base_checkpoint_path: str | Path | None = None,
    sigma_reg: float = 1.0,
    sigma_mse: float = 1.0,
    horizon: int = 24,
    dropout: float = 0.1,
    seed: int = 0,
    lr: float | None = None,
    weight_decay: float = 1e-4,
    max_epochs: int | None = None,
    patience: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train MSE or bilevel-conditioned model (RevIN / MarketFiLM) with per-market unscaling."""
    set_seed(seed)
    model = ConditionedForecaster(
        arch_name,
        seq_len=seq_len,
        n_features=n_features,
        hidden_dim=hidden_dim,
        horizon=horizon,
        dropout=dropout,
        use_revin=use_revin,
        num_markets=num_markets,
    ).to(device)
    if gamma > 0.0 and base_checkpoint_path is not None:
        model.load_state_dict(torch.load(base_checkpoint_path, map_location=device, weights_only=True))
    n_params = count_parameters(model)

    eff_lr = lr if lr is not None else (3e-4 if gamma > 0.0 else 1e-3)
    eff_epochs = max_epochs if max_epochs is not None else (45 if gamma > 0.0 else 120)
    eff_patience = patience if patience is not None else (10 if gamma > 0.0 else 15)

    mean_lut, std_lut = _build_scale_luts(market_scales, price_mean, price_std, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4 if gamma > 0.0 else 5
    )

    best_val_obj = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    wait = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    epoch_run = 0
    for epoch in range(1, eff_epochs + 1):
        epoch_run = epoch
        model.train()
        for batch in loaders["train"]:
            xb, yb, pb, mb = (
                batch[0].to(device),
                batch[1].to(device),
                batch[2].to(device),
                batch[3].to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            y_hat = model(xb, market_id=mb)
            mse = F.mse_loss(y_hat, yb)
            if gamma == 0.0:
                loss = mse
            else:
                ocb = batch[4].to(device)
                if market_scales:
                    m_idx = mb.clamp(max=len(mean_lut) - 1)
                    p_hat = y_hat * std_lut[m_idx].unsqueeze(1) + mean_lut[m_idx].unsqueeze(1)
                else:
                    p_hat = y_hat * price_std + price_mean
                u_hat = battery_qp_solve(p_hat, solver)
                regret = (battery_cost_torch(u_hat, pb, solver) - ocb).mean()
                loss = gamma * (regret / sigma_reg) + (1.0 - gamma) * (mse / sigma_mse)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if gamma == 0.0:
            model.eval()
            val_losses = []
            with torch.inference_mode():
                for batch in loaders["val"]:
                    xb, yb, mb = batch[0].to(device), batch[1].to(device), batch[3].to(device)
                    val_losses.append(F.mse_loss(model(xb, market_id=mb), yb).item() * len(xb))
            val_obj = float(sum(val_losses) / len(loaders["val"].dataset))  # type: ignore[arg-type]
        else:
            vm = evaluate_conditioned_model(
                model, loaders["val"], price_mean, price_std, solver, device, market_scales=market_scales
            )
            val_obj = gamma * (vm["regret"] / sigma_reg) + (1.0 - gamma) * (vm["mse_scaled"] / sigma_mse)
        scheduler.step(val_obj)

        if val_obj < best_val_obj - 1e-6:
            best_val_obj = val_obj
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= eff_patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    )

    assert best_state is not None
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)

    val_metrics = evaluate_conditioned_model(
        model, loaders["val"], price_mean, price_std, solver, device, market_scales=market_scales
    )
    res = {
        "arch": arch_name,
        "seq_len": seq_len,
        "horizon": horizon,
        "hidden_dim": hidden_dim,
        "use_revin": use_revin,
        "num_markets": num_markets,
        "gamma": gamma,
        "seed": seed,
        "n_params": n_params,
        "epochs_run": epoch_run,
        "best_epoch": best_epoch,
        "train_time_s": float(train_time_s),
        "peak_vram_mb": peak_vram_mb,
        "val": _strip_daily_arrays(val_metrics),
        "model": model,
    }
    del optimizer, scheduler, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


@torch.inference_mode()
def predict_exogenous_prices(
    model: ExogenousFusionForecaster,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    price_mean: float,
    price_std: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict prices for exogenous loaders (X_past, Z_fut, y_s, p_raw[, oracle])."""
    model.eval()
    preds_s, tgts_s, tgts_raw, ocosts = [], [], [], []
    for batch in loader:
        xp, zf, yb, pb = batch[0].to(device), batch[1].to(device), batch[2], batch[3]
        oc = batch[4] if len(batch) > 4 else None
        out = model(xp, zf)
        preds_s.append(out.detach().cpu().numpy())
        tgts_s.append(yb.numpy())
        tgts_raw.append(pb.numpy())
        if oc is not None:
            ocosts.append(oc.numpy())

    y_hat_s = np.concatenate(preds_s, axis=0)
    y_true_s = np.concatenate(tgts_s, axis=0)
    p_true = np.concatenate(tgts_raw, axis=0).astype(np.float64)
    p_hat = (y_hat_s * price_std + price_mean).astype(np.float64)
    oc_arr = np.concatenate(ocosts, axis=0).astype(np.float64) if ocosts else np.zeros(len(p_true))
    return y_hat_s, y_true_s, p_hat, p_true, oc_arr


@torch.inference_mode()
def evaluate_exogenous_model(
    model: ExogenousFusionForecaster,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    price_mean: float,
    price_std: float,
    solver: BatteryQPSolver,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exogenous forecaster on MSE, RMSE, MAE, Regret, and Oracle Capture."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    y_hat_s, y_true_s, p_hat, p_true, oc_arr = predict_exogenous_prices(
        model, loader, price_mean, price_std, device
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - t0) * 1000.0
    return _finalize_eval_metrics(y_hat_s, y_true_s, p_hat, p_true, oc_arr, solver, inference_ms)


def train_exogenous_model(
    arch_name: str,
    seq_len: int,
    n_past_features: int,
    n_fut_features: int,
    hidden_dim: int,
    loaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]],
    price_mean: float,
    price_std: float,
    solver: BatteryQPSolver,
    device: torch.device,
    gamma: float = 0.0,
    base_checkpoint_path: str | Path | None = None,
    sigma_reg: float = 1.0,
    sigma_mse: float = 1.0,
    horizon: int = 24,
    dropout: float = 0.1,
    seed: int = 0,
    lr: float | None = None,
    weight_decay: float = 1e-4,
    max_epochs: int | None = None,
    patience: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train MSE or warm-started bilevel exogenous NWP+load forecaster."""
    set_seed(seed)
    model = ExogenousFusionForecaster(
        arch_name,
        seq_len=seq_len,
        n_past_features=n_past_features,
        n_fut_features=n_fut_features,
        hidden_dim=hidden_dim,
        horizon=horizon,
        dropout=dropout,
    ).to(device)
    if gamma > 0.0 and base_checkpoint_path is not None:
        model.load_state_dict(torch.load(base_checkpoint_path, map_location=device, weights_only=True))
    n_params = count_parameters(model)

    eff_lr = lr if lr is not None else (3e-4 if gamma > 0.0 else 1e-3)
    eff_epochs = max_epochs if max_epochs is not None else (50 if gamma > 0.0 else 120)
    eff_patience = patience if patience is not None else (10 if gamma > 0.0 else 15)

    optimizer = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4 if gamma > 0.0 else 5
    )

    best_val_obj = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    wait = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    epoch_run = 0
    for epoch in range(1, eff_epochs + 1):
        epoch_run = epoch
        model.train()
        for batch in loaders["train"]:
            xp, zf, yb, pb = (
                batch[0].to(device),
                batch[1].to(device),
                batch[2].to(device),
                batch[3].to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            y_hat = model(xp, zf)
            mse = F.mse_loss(y_hat, yb)
            if gamma == 0.0:
                loss = mse
            else:
                ocb = batch[4].to(device)
                p_hat = y_hat * price_std + price_mean
                u_hat = battery_qp_solve(p_hat, solver)
                regret = (battery_cost_torch(u_hat, pb, solver) - ocb).mean()
                loss = gamma * (regret / sigma_reg) + (1.0 - gamma) * (mse / sigma_mse)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if gamma == 0.0:
            model.eval()
            val_losses = []
            with torch.inference_mode():
                for batch in loaders["val"]:
                    xp, zf, yb = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                    val_losses.append(F.mse_loss(model(xp, zf), yb).item() * len(xp))
            val_obj = float(sum(val_losses) / len(loaders["val"].dataset))  # type: ignore[arg-type]
        else:
            vm = evaluate_exogenous_model(model, loaders["val"], price_mean, price_std, solver, device)
            val_obj = gamma * (vm["regret"] / sigma_reg) + (1.0 - gamma) * (vm["mse_scaled"] / sigma_mse)
        scheduler.step(val_obj)

        if val_obj < best_val_obj - 1e-6:
            best_val_obj = val_obj
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= eff_patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    )

    assert best_state is not None
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)

    val_metrics = evaluate_exogenous_model(model, loaders["val"], price_mean, price_std, solver, device)
    test_metrics = evaluate_exogenous_model(model, loaders["test"], price_mean, price_std, solver, device)
    res = {
        "arch": arch_name,
        "seq_len": seq_len,
        "horizon": horizon,
        "hidden_dim": hidden_dim,
        "n_fut_features": n_fut_features,
        "gamma": gamma,
        "seed": seed,
        "n_params": n_params,
        "epochs_run": epoch_run,
        "best_epoch": best_epoch,
        "train_time_s": float(train_time_s),
        "peak_vram_mb": peak_vram_mb,
        "val": _strip_daily_arrays(val_metrics),
        "test": _strip_daily_arrays(test_metrics),
        "test_daily_regret": test_metrics["daily_regret"],
    }
    del model, optimizer, scheduler, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res

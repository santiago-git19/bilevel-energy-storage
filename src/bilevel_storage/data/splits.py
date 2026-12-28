"""Chronological causal windowing, scaling, and multi-market loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

FEATURE_COLS = [
    "price_scaled",
    "load_scaled",
    "wind_scaled",
    "solar_scaled",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def build_feature_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load an hourly market CSV and append cyclical UTC calendar features."""
    df = pd.read_csv(csv_path, parse_dates=["utc_timestamp"], index_col="utc_timestamp")
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    assert len(df) % 24 == 0, f"Expected full 24h days, got {len(df)} rows"
    assert int(df.isna().sum().sum()) == 0, "NaNs found in processed CSV"

    hours = df.index.hour.to_numpy()
    dows = df.index.dayofweek.to_numpy()
    df["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dows / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dows / 7.0)
    return df


def _fit_scaler_arrays(
    df: pd.DataFrame,
    train_end_hour: int,
    stats: dict[str, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    phys_cols = ["price", "load", "wind", "solar"]
    if stats is None:
        stats = {}
        train_slice = df.iloc[:train_end_hour]
        for c in phys_cols:
            mu = float(train_slice[c].mean())
            sd = float(train_slice[c].std(ddof=0))
            stats[c] = (mu, sd if sd > 1e-8 else 1.0)
    for c in phys_cols:
        mu, sd = stats[c]
        df[f"{c}_scaled"] = (df[c] - mu) / sd
    return df[FEATURE_COLS].to_numpy(dtype=np.float32), stats


def prepare_splits(
    csv_path: str | Path,
    seq_len: int = 168,
    max_seq_len: int = 168,
    horizon: int = 24,
    val_start_date: str = "2018-07-01",
    test_start_date: str = "2019-01-01",
    scaler_stats: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Create strictly causal daily windows (past seq_len h -> next horizon h) with train-only scaling."""
    df = build_feature_dataframe(csv_path)
    n_days_total = len(df) // 24
    horizon_days = (horizon + 23) // 24

    day_dates = np.array([str(df.index[24 * d].date()) for d in range(n_days_total)])
    start_day = max_seq_len // 24
    val_matches = np.where(day_dates == val_start_date)[0]
    test_matches = np.where(day_dates == test_start_date)[0]
    if len(val_matches) == 0 or len(test_matches) == 0:
        raise ValueError(f"Split dates {val_start_date}/{test_start_date} not found in CSV.")
    val_start = int(val_matches[0])
    test_start = int(test_matches[0])
    # Ensure train target hours never overlap validation inputs
    train_end_hour = val_start * 24

    features_all, fitted_stats = _fit_scaler_arrays(df, train_end_hour, stats=scaler_stats)
    prices_raw = df["price"].to_numpy(dtype=np.float32)
    prices_scaled = df["price_scaled"].to_numpy(dtype=np.float32)

    train_days = np.arange(start_day, val_start - horizon_days + 1)
    val_days = np.arange(val_start, test_start - horizon_days + 1)
    test_days = np.arange(test_start, n_days_total - horizon_days + 1)

    def build_split(days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        xs, ys_s, ys_raw, dts = [], [], [], []
        for d in days:
            t0 = 24 * int(d)
            xs.append(features_all[t0 - seq_len : t0])
            ys_s.append(prices_scaled[t0 : t0 + horizon])
            ys_raw.append(prices_raw[t0 : t0 + horizon])
            dts.append(day_dates[int(d)])
        return (
            np.asarray(xs, dtype=np.float32),
            np.asarray(ys_s, dtype=np.float32),
            np.asarray(ys_raw, dtype=np.float64),
            dts,
        )

    p_mean, p_std = fitted_stats["price"]
    return {
        "train": build_split(train_days),
        "val": build_split(val_days),
        "test": build_split(test_days),
        "price_mean": p_mean,
        "price_std": p_std,
        "scaler_stats": fitted_stats,
        "n_days": {"train": len(train_days), "val": len(val_days), "test": len(test_days)},
    }


def prepare_multimarket_splits(
    csv_paths: dict[str, str | Path],
    source_market: str = "DE",
    seq_len: int = 24,
    max_seq_len: int = 168,
    horizon: int = 24,
    val_start_date: str = "2018-07-01",
    test_start_date: str = "2019-01-01",
) -> dict[str, Any]:
    """Pool standardized windows across markets while preserving per-market evaluation splits."""
    per_market: dict[str, dict[str, Any]] = {}
    for market, path in csv_paths.items():
        per_market[market] = prepare_splits(
            path,
            seq_len=seq_len,
            max_seq_len=max_seq_len,
            horizon=horizon,
            val_start_date=val_start_date,
            test_start_date=test_start_date,
        )

    # Normalized target evaluation uses source market price scale or per-market prices in EUR/MWh
    pooled_x, pooled_ys, pooled_pr, pooled_m = [], [], [], []
    pooled_val_x, pooled_val_ys, pooled_val_pr, pooled_val_m = [], [], [], []
    market_names = list(csv_paths.keys())
    market_scales: dict[int, tuple[float, float]] = {}
    for m_idx, (_m, sp) in enumerate(per_market.items()):
        market_scales[m_idx] = (float(sp["price_mean"]), float(sp["price_std"]))
        xt, yst, prt, _ = sp["train"]
        xv, ysv, prv, _ = sp["val"]
        pooled_x.append(xt)
        pooled_ys.append(yst)
        pooled_pr.append(prt)
        pooled_m.append(np.full(len(xt), m_idx, dtype=np.int64))
        pooled_val_x.append(xv)
        pooled_val_ys.append(ysv)
        pooled_val_pr.append(prv)
        pooled_val_m.append(np.full(len(xv), m_idx, dtype=np.int64))

    src = per_market[source_market]
    return {
        "per_market": per_market,
        "market_names": market_names,
        "market_scales": market_scales,
        "pooled": {
            "train": (
                np.concatenate(pooled_x, axis=0),
                np.concatenate(pooled_ys, axis=0),
                np.concatenate(pooled_pr, axis=0),
                [],
            ),
            "val": (
                np.concatenate(pooled_val_x, axis=0),
                np.concatenate(pooled_val_ys, axis=0),
                np.concatenate(pooled_val_pr, axis=0),
                [],
            ),
            "test": src["test"],
            "train_market_ids": np.concatenate(pooled_m, axis=0),
            "val_market_ids": np.concatenate(pooled_val_m, axis=0),
        },
        "price_mean": src["price_mean"],
        "price_std": src["price_std"],
    }


def make_conditioned_dataloaders(
    splits: dict[str, Any],
    batch_size: int = 64,
    oracle_costs: dict[str, np.ndarray] | None = None,
    market_ids: dict[str, np.ndarray] | None = None,
    default_market_id: int = 0,
    shuffle_train: bool = True,
) -> dict[str, DataLoader[tuple[torch.Tensor, ...]]]:
    """Wrap multi-market splits into DataLoaders carrying (X, y_s, p_raw, market_id[, oracle_cost])."""
    loaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]] = {}
    for split_name in ["train", "val", "test"]:
        if split_name not in splits:
            continue
        X_s, y_s, p_raw, _ = splits[split_name]
        if market_ids is not None and split_name in market_ids:
            m_arr = market_ids[split_name]
        elif f"{split_name}_market_ids" in splits:
            m_arr = splits[f"{split_name}_market_ids"]
        else:
            m_arr = np.full(len(X_s), default_market_id, dtype=np.int64)
        tensors = [
            torch.tensor(X_s, dtype=torch.float32),
            torch.tensor(y_s, dtype=torch.float32),
            torch.tensor(p_raw, dtype=torch.float32),
            torch.tensor(m_arr, dtype=torch.long),
        ]
        if oracle_costs is not None and split_name in oracle_costs:
            tensors.append(torch.tensor(oracle_costs[split_name], dtype=torch.float32))
        ds = TensorDataset(*tensors)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train" and shuffle_train),
            drop_last=False,
        )
    return loaders


def prepare_exogenous_splits(
    de_csv: str | Path,
    weather_csv: str | Path,
    seq_len: int = 24,
    max_seq_len: int = 168,
    horizon: int = 24,
    feature_mode: str = "full",
    val_start_date: str = "2018-07-01",
    test_start_date: str = "2019-01-01",
) -> dict[str, Any]:
    """Create strictly causal past windows paired with day-ahead/48h future exogenous forecasts."""
    df_e = build_feature_dataframe(de_csv)
    df_w = pd.read_csv(weather_csv, parse_dates=["utc_timestamp"], index_col="utc_timestamp")
    df_w.index = pd.to_datetime(df_w.index, utc=True)
    df_w = df_w.reindex(df_e.index)
    assert int(df_w.isna().sum().sum()) == 0, "NaNs found aligning weather CSV to electricity index"

    df = df_e.join(df_w)
    if "load_forecast" not in df.columns:
        df["load_forecast"] = df["load"]

    n_days_total = len(df) // 24
    horizon_days = (horizon + 23) // 24
    day_dates = np.array([str(df.index[24 * d].date()) for d in range(n_days_total)])
    start_day = max_seq_len // 24
    val_start = int(np.where(day_dates == val_start_date)[0][0])
    test_start = int(np.where(day_dates == test_start_date)[0][0])
    train_end_hour = val_start * 24

    past_arr, fitted_stats = _fit_scaler_arrays(df, train_end_hour, stats=None)

    weather_cols = [
        "wind_north_100m",
        "wind_central_100m",
        "solar_south",
        "solar_central",
        "temp_central",
    ]
    exo_phys_cols = ["load_forecast"] + weather_cols
    train_slice = df.iloc[:train_end_hour]
    for c in exo_phys_cols:
        mu = float(train_slice[c].mean())
        sd = float(train_slice[c].std(ddof=0))
        sd = sd if sd > 1e-8 else 1.0
        fitted_stats[c] = (mu, sd)
        df[f"{c}_scaled"] = (df[c] - mu) / sd

    cal_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
    if feature_mode == "load_only":
        fut_cols = ["load_forecast_scaled"] + cal_cols
    elif feature_mode == "weather_only":
        fut_cols = [f"{c}_scaled" for c in weather_cols] + cal_cols
    elif feature_mode == "full":
        fut_cols = [f"{c}_scaled" for c in exo_phys_cols] + cal_cols
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")

    fut_arr = df[fut_cols].to_numpy(dtype=np.float32)
    prices_raw = df["price"].to_numpy(dtype=np.float32)
    prices_scaled = df["price_scaled"].to_numpy(dtype=np.float32)

    train_days = np.arange(start_day, val_start - horizon_days + 1)
    val_days = np.arange(val_start, test_start - horizon_days + 1)
    test_days = np.arange(test_start, n_days_total - horizon_days + 1)

    def build_split(days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        xs, zf, ys_s, ys_raw, dts = [], [], [], [], []
        for d in days:
            t0 = 24 * int(d)
            xs.append(past_arr[t0 - seq_len : t0])
            zf.append(fut_arr[t0 : t0 + horizon])
            ys_s.append(prices_scaled[t0 : t0 + horizon])
            ys_raw.append(prices_raw[t0 : t0 + horizon])
            dts.append(day_dates[int(d)])
        return (
            np.asarray(xs, dtype=np.float32),
            np.asarray(zf, dtype=np.float32),
            np.asarray(ys_s, dtype=np.float32),
            np.asarray(ys_raw, dtype=np.float64),
            dts,
        )

    p_mean, p_std = fitted_stats["price"]
    return {
        "train": build_split(train_days),
        "val": build_split(val_days),
        "test": build_split(test_days),
        "price_mean": p_mean,
        "price_std": p_std,
        "n_past_features": past_arr.shape[1],
        "n_fut_features": fut_arr.shape[1],
        "fut_cols": fut_cols,
        "scaler_stats": fitted_stats,
    }


def make_exogenous_dataloaders(
    splits: dict[str, Any],
    batch_size: int = 64,
    oracle_costs: dict[str, np.ndarray] | None = None,
    shuffle_train: bool = True,
) -> dict[str, DataLoader[tuple[torch.Tensor, ...]]]:
    """Wrap exogenous splits into DataLoaders carrying (X_past, Z_fut, y_s, p_raw[, oracle_cost])."""
    loaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]] = {}
    for split_name in ["train", "val", "test"]:
        if split_name not in splits:
            continue
        X_p, Z_f, y_s, p_raw, _ = splits[split_name]
        tensors = [
            torch.tensor(X_p, dtype=torch.float32),
            torch.tensor(Z_f, dtype=torch.float32),
            torch.tensor(y_s, dtype=torch.float32),
            torch.tensor(p_raw, dtype=torch.float32),
        ]
        if oracle_costs is not None and split_name in oracle_costs:
            tensors.append(torch.tensor(oracle_costs[split_name], dtype=torch.float32))
        ds = TensorDataset(*tensors)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train" and shuffle_train),
            drop_last=False,
        )
    return loaders


def make_dataloaders(
    splits: dict[str, Any],
    batch_size: int = 64,
    oracle_costs: dict[str, np.ndarray] | None = None,
    shuffle_train: bool = True,
) -> dict[str, DataLoader[tuple[torch.Tensor, ...]]]:
    """Wrap numpy split tuples into PyTorch DataLoaders."""
    loaders: dict[str, DataLoader[tuple[torch.Tensor, ...]]] = {}
    for split_name in ["train", "val", "test"]:
        if split_name not in splits:
            continue
        X_s, y_s, p_raw, _ = splits[split_name]
        tensors = [
            torch.tensor(X_s, dtype=torch.float32),
            torch.tensor(y_s, dtype=torch.float32),
            torch.tensor(p_raw, dtype=torch.float32),
        ]
        if oracle_costs is not None and split_name in oracle_costs:
            tensors.append(torch.tensor(oracle_costs[split_name], dtype=torch.float32))
        ds = TensorDataset(*tensors)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train" and shuffle_train),
            drop_last=False,
        )
    return loaders

"""Command-line interface for reproducible data prep, training, MPC, and benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bilevel_storage.config import load_config
from bilevel_storage.data.opsd import prepare_opsd_markets
from bilevel_storage.data.splits import make_dataloaders, prepare_splits
from bilevel_storage.optimization.mpc import run_rolling_mpc
from bilevel_storage.optimization.qp_layer import BatteryQPSolver, precompute_oracle
from bilevel_storage.training.benchmarks import benchmark_qp_solvers
from bilevel_storage.training.engine import train_bilevel_model, train_mse_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="bilevel-storage", description="Decision-focused battery bidding CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-data", help="Download and clean OPSD European hourly series.")
    p_prep.add_argument("--config", required=True, help="Path to YAML config file.")

    p_train = sub.add_parser("train", help="Run MSE warm-start + bilevel sweep from YAML config.")
    p_train.add_argument("--config", required=True, help="Path to YAML config file.")
    p_train.add_argument("--arch", default="GRU", help="Model architecture name.")
    p_train.add_argument("--seq-len", type=int, default=24, help="Historical lookback length in hours.")

    p_bench = sub.add_parser("benchmark", help="Benchmark OSQP-KKT against qpth (OptNet).")
    p_bench.add_argument("--config", required=True, help="Path to YAML config file.")

    p_mpc = sub.add_parser("evaluate-mpc", help="Run 48-hour Rolling-Horizon MPC Oracle benchmark.")
    p_mpc.add_argument("--config", required=True, help="Path to YAML config file.")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "prepare-data":
        markets = cfg.markets if cfg.markets else [cfg.market]
        rep = prepare_opsd_markets(markets, out_dir=cfg.data_dir)
        print(json.dumps(rep, indent=2))
    elif args.command == "train":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        csv_path = Path(cfg.data_dir) / f"{cfg.market.lower()}_electricity_hourly.csv"
        splits = prepare_splits(
            csv_path,
            seq_len=args.seq_len,
            max_seq_len=cfg.max_seq_len,
            horizon=cfg.horizon,
            val_start_date=cfg.val_start_date,
            test_start_date=cfg.test_start_date,
        )
        solver = BatteryQPSolver(
            horizon=cfg.horizon,
            alpha=cfg.battery.alpha,
            beta=cfg.battery.beta,
            u_max=cfg.battery.u_max,
            s_max=cfg.battery.s_max,
            s0=cfg.battery.s0,
            s_ref=cfg.battery.s_ref,
        )
        oracle_costs = {k: precompute_oracle(splits[k][2], solver)[1] for k in ["train", "val", "test"]}
        loaders = make_dataloaders(splits, batch_size=cfg.training.batch_size, oracle_costs=oracle_costs)

        ckpt_dir = Path("checkpoints")
        seed = cfg.training.seeds[0]
        base_ckpt = ckpt_dir / f"{args.arch}_L{args.seq_len}_s{seed}_mse.pt"
        r0 = train_mse_model(
            args.arch,
            args.seq_len,
            8,
            cfg.training.hidden_dim,
            loaders,
            splits["price_mean"],
            splits["price_std"],
            solver,
            device,
            horizon=cfg.horizon,
            dropout=cfg.training.dropout,
            seed=seed,
            lr=cfg.training.mse_lr,
            weight_decay=cfg.training.weight_decay,
            max_epochs=cfg.training.mse_max_epochs,
            patience=cfg.training.mse_patience,
            checkpoint_path=base_ckpt,
        )
        rb = train_bilevel_model(
            args.arch,
            args.seq_len,
            8,
            cfg.training.hidden_dim,
            loaders,
            splits["price_mean"],
            splits["price_std"],
            solver,
            device,
            base_checkpoint_path=base_ckpt,
            gamma=0.75,
            sigma_reg=max(1e-4, float(r0["val"]["regret"])),
            sigma_mse=max(1e-4, float(r0["val"]["mse_scaled"])),
            horizon=cfg.horizon,
            dropout=cfg.training.dropout,
            seed=seed,
            lr=cfg.training.bilevel_lr,
            weight_decay=cfg.training.weight_decay,
            max_epochs=cfg.training.bilevel_max_epochs,
            patience=cfg.training.bilevel_patience,
        )
        print("MSE:", {k: round(v, 4) for k, v in r0["test"].items()})
        print("Bilevel (g=0.75):", {k: round(v, 4) for k, v in rb["test"].items()})
    elif args.command == "benchmark":
        csv_path = Path(cfg.data_dir) / f"{cfg.market.lower()}_electricity_hourly.csv"
        splits = prepare_splits(csv_path, seq_len=24, max_seq_len=cfg.max_seq_len)
        rep = benchmark_qp_solvers(
            splits["train"][2],
            alpha=cfg.battery.alpha,
            beta=cfg.battery.beta,
            u_max=cfg.battery.u_max,
            s_max=cfg.battery.s_max,
            s0=cfg.battery.s0,
            s_ref=cfg.battery.s_ref,
        )
        print(json.dumps(rep, indent=2))
    elif args.command == "evaluate-mpc":
        csv_path = Path(cfg.data_dir) / f"{cfg.market.lower()}_electricity_hourly.csv"
        sp = prepare_splits(csv_path, seq_len=24, max_seq_len=cfg.max_seq_len, horizon=48)
        _, _, p_test_48, _ = sp["test"]
        # Append final day so consecutive 365 days match cleanly
        p_tail = np.concatenate([p_test_48[-1, 24:], p_test_48[-1, 24:]])[None, :]
        p_test_full = np.vstack([p_test_48, p_tail])
        solver_48 = BatteryQPSolver(horizon=48, alpha=cfg.battery.alpha, beta=cfg.battery.beta)
        mpc_res = run_rolling_mpc(p_test_full, p_test_full, solver_48, s0_init=cfg.battery.s0)
        print(f"48h Rolling-Horizon Oracle mean daily profit: {mpc_res['mean_daily_profit']:.3f} EUR/day")


if __name__ == "__main__":
    main()

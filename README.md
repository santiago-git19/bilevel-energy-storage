# Decision-Focused Bilevel Learning for Grid-Scale Energy Storage Arbitrage

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![OSQP](https://img.shields.io/badge/Solver-OSQP%20%2B%20KKT-1d7a52.svg)](https://osqp.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **Predict-then-Optimize** research library that differentiates through a convex battery dispatch Quadratic Program (QP) inside causal electricity price forecasters, combining a **pre-factorized OSQP + exact KKT active-set layer**, **48-hour Rolling-Horizon Model Predictive Control (MPC)**, and **multi-market European validation** (`DE`, `DK1`, `DK2`), complete with an interactive **Streamlit** dispatch explorer.

<p align="center">
  <img src="assets/architecture_diagram.png" alt="End-to-end Bilevel Forecasting and Rolling-Horizon MPC Architecture" width="95%"/>
</p>

> **Project Origin & Technical Reports:** This repository is an independent open-source extension of a course project for *Computational Models* (Double Degree in Mathematics and Computer Engineering, University of Málaga), expanding the original Spanish course report ([`docs/Lab6_paper_es.pdf`](docs/Lab6_paper_es.pdf)) into a full empirical benchmark and technical report ([`docs/paper_en.pdf`](docs/paper_en.pdf)).

---

## Why Bilevel Optimization Beats Two-Stage MSE

Conventional two-stage pipelines train a neural network to minimize uniform Mean Squared Error (MSE) and feed predicted prices $\hat{\mathbf{p}}$ to a downstream battery optimizer $\mathbf{u}^{\ast}(\hat{\mathbf{p}})$. However, MSE weights every hour equally: prediction errors during hours when power limits ($|u_h| = u_{\max}$) or State-of-Charge bounds ($s_h \in \lbrace 0, 1\rbrace$) already bind have **zero** operational effect, whereas errors around solar charging valleys and evening discharge ramps directly degrade realized profit.

We solve the exact convex dispatch QP inside every training step and backpropagate task **Regret** via the KKT active-set linear system:

$$\mathrm{Regret}(\hat{\mathbf{p}}, \mathbf{p}_{\mathrm{true}}) = J(\mathbf{u}^{\ast}(\hat{\mathbf{p}}), \mathbf{p}_{\mathrm{true}}) - J(\mathbf{u}^{\ast}(\mathbf{p}_{\mathrm{true}}), \mathbf{p}_{\mathrm{true}})$$

$$\frac{\partial J}{\partial \theta} = \left(\frac{\partial J}{\partial \mathbf{u}^{\ast}}\right) \left(\frac{\partial \mathbf{u}^{\ast}}{\partial \hat{\mathbf{p}}}\right)_{\text{KKT}} \left(\frac{\partial \hat{\mathbf{p}}}{\partial \theta}\right)$$

At inference time, deployment requires **no solver inside the neural network**: a single forward pass produces task-aligned day-ahead schedules.

---

## Key Verified Results

### 1. Pre-Factorized OSQP-KKT Solver Benchmark (`B=64`, 14 Batches/Epoch)

Because the QP Hessian $Q = \alpha I_H + \beta L_H^\top L_H$ and constraint matrix $A$ depend only on fixed battery parameters, caching a single OSQP factorization removes repeated setup overhead while matching OptNet's `qpth` in `float64` and passing `torch.autograd.gradcheck`.

| Differentiable QP Backend | Forward (s/epoch) | Backward (s/epoch) | Total (s/epoch) | Batch Latency | Speedup (OSQP-KKT) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OSQP-KKT (Ours, pre-factorized)** | **0.192** | 0.199 | **0.391 ± 0.024** | **27.9 ms** | **1.00× (baseline)** |
| `qpth` (OptNet CPU) | 0.802 | **0.056** | 0.858 ± 0.024 | 61.3 ms | 2.20× faster |
| `qpth` (OptNet CUDA) | 1.082 | 0.053 | 1.134 ± 0.060 | 81.0 ms | 2.90× faster |
| Naive `CVXPY` (OSQP, no prefactor) | 2.443 | 0.206 | 2.650 ± 0.004 | 189.3 ms | 6.78× faster |

<p align="center">
  <img src="assets/fig1_solver_benchmark.png" alt="Differentiable QP Solver Speedup Benchmark" width="90%"/>
</p>

### 2. Unified Benchmark Across 6 Neural Families on Germany (2019 Test, 5 Seeds)

Warm-started bilevel training with hybrid loss $(1-\gamma)\,\mathrm{MSE}/\sigma_{\mathrm{mse}} + \gamma\,\mathrm{Regret}/\sigma_{\mathrm{reg}}$ reduces operational Regret across every architecture (one-sided paired Wilcoxon test over the 365 test days of 2019; 24h Oracle profit is $21.42\;\text{EUR/day}$ and weekly persistence has $4.95\;\text{EUR/day}$ regret).

| Architecture ($L^*$) | Parameters | MSE Regret ($\gamma=0$) | Bilevel Regret ($\gamma^*$) | Regret Change | Balanced RMSE ($\gamma=0.75$) | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLP` (24) | 44.3k | $3.516 \pm 0.041$ | **$3.132 \pm 0.057$** ($\gamma=1.0$) | **-10.94%** | $10.06$ (vs. $10.11$) | $4.10\times 10^{-22}$ |
| `GRU` (24) | 56.1k | $3.653 \pm 0.037$ | **$3.229 \pm 0.037$** ($\gamma=1.0$) | **-11.58%** | **$9.91$** (vs. $9.97$) | $1.17\times 10^{-18}$ |
| `LSTM` (24) | 73.8k | $3.743 \pm 0.111$ | **$3.406 \pm 0.042$** ($\gamma=1.0$) | **-8.95%** | $10.23$ (vs. $10.36$) | $1.36\times 10^{-18}$ |
| `GRUAttn` (72) | 72.8k | $4.793 \pm 0.189$ | **$3.653 \pm 0.186$** ($\gamma=1.0$) | **-23.76%** | $10.25$ (vs. $10.58$) | $4.55\times 10^{-30}$ |
| `DLinear` (168) | 36.4k | $3.649 \pm 0.136$ | **$3.323 \pm 0.064$** ($\gamma=1.0$) | **-8.93%** | $9.97$ ($\gamma=0.50$) | $8.20\times 10^{-13}$ |
| `CausalPatchTransformer` (24) | 307.5k | $3.799 \pm 0.079$ | **$3.349 \pm 0.067$** ($\gamma=1.0$) | **-11.85%** | $10.48$ (vs. $10.52$) | $3.63\times 10^{-34}$ |

<p align="center">
  <img src="assets/fig2_bilevel_all_models.png" alt="Unified Bilevel Regret and Accuracy Pareto Front" width="90%"/>
</p>

### 3. 48-Hour Rolling-Horizon MPC (`H=48`, 364 Consecutive Test Days)

Removing the forced midnight SoC reset ($s_{24}=0.5$) via a 48h Rolling-Horizon MPC layer unlocks inter-day energy arbitrage, lifting annual profit across all evaluated models:

| Controller / Model | 24h Decoupled (EUR/d) | 48h Rolling MPC (EUR/d) | MPC Gain | Annual Uplift | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Oracle Upper Bound | $21.418$ | $22.814$ | +6.52% | +509.6 EUR/yr | --- |
| `GRU` Bilevel ($\gamma=0.75$) | $18.123 \pm 0.075$ | $19.392 \pm 0.057$ | **+7.00%** | **+463.2 EUR/yr** | $1.12\times 10^{-7}$ |
| `GRU` Bilevel ($\gamma=1.00$) | $18.217 \pm 0.034$ | **$19.422 \pm 0.056$** | +6.62% | +439.9 EUR/yr | $4.68\times 10^{-7}$ |
| `DLinear` Bilevel ($\gamma=1.00$) | $18.112 \pm 0.065$ | **$19.324 \pm 0.094$** | +6.70% | +442.6 EUR/yr | $1.80\times 10^{-4}$ |

<p align="center">
  <img src="assets/fig3_rolling_mpc_48h.png" alt="48h Rolling-Horizon MPC vs 24h Decoupled Dispatch" width="90%"/>
</p>

### 4. Multi-Market Scaling (`DE + DK1 + DK2`) & Zero-Shot OOD Transfer

Evaluating German-trained checkpoints zero-shot on West and East Denmark (`DK1`, `DK2`) and comparing against $3\times$ cross-market pooling shows a clear architectural contrast:
- **Zero-Shot Transfer:** Bilevel training on Germany improves out-of-distribution regret in Denmark without fine-tuning, especially for `DLinear` across both Danish bidding zones.
- **Cross-Market Scaling:** While unconditioned recurrent bottlenecks lose German specialization under naive pooling, **`DLinear` scales positively across all three markets**, reaching **$3.04\;\text{EUR/day}$** regret on Germany ($\gamma=1.00$).

<p align="center">
  <img src="assets/fig4_multimarket_ood.png" alt="Multi-Market 3x Scaling and Zero-Shot OOD Transfer" width="90%"/>
</p>

### 5. KKT Sensitivity & Temporal Attention Interpretability

Normalized KKT gradients concentrate on the morning solar valley and evening ramp where dispatch decisions actually change, while dropping nearly to zero at the saturated evening discharge peak (`17:00` UTC) and the daily balance hour (`23:00` UTC).

<p align="center">
  <img src="assets/fig5_interpretability.png" alt="KKT Sensitivity, Attention Peaks, and 2019-04-23 Dispatch" width="92%"/>
</p>

### 6. Market Conditioning (`RevIN` & `MarketFiLM`) for Multi-Market Transfer

Adding **causal `RevIN`** (window-level normalization using only past prices) and zero-initialized **`MarketFiLM`** zone embeddings with exact per-zone bilevel unscaling removes the recurrent pooling dilution on Germany and makes zero-shot bilevel transfer statistically significant across every architecture on Denmark:

| Model | Naive Pooled DE ($\gamma=1$) | `RevIN` Pooled DE | **`RevIN+FiLM` Pooled DE** | `RevIN` Zero-Shot `DK2` ($\gamma=0.75$) |
| :--- | :---: | :---: | :---: | :---: |
| `GRU` (`L=24`) | $3.531$ | $3.347$ | **$3.275$** (-7.3%) | $3.530$ (vs. $3.772$ naive) |
| `StackedLSTM` (`L=72`) | $3.435$ | $3.417$ | **$3.306$** (-3.8%) | $3.658$ (best pooled DK2: **$3.233$**) |
| `CausalPatchTransformer` (`L=24`) | $3.336$ | **$3.270$** | $3.280$ (-1.7%) | $3.671$ (vs. $3.927$ naive, $p=1.35\times 10^{-6}$) |

<p align="center">
  <img src="assets/fig6_market_conditioning.png" alt="Market Conditioning Pooling Recovery and Zero-Shot Transfer" width="90%"/>
</p>

### 7. Exogenous Open-Meteo NWP + ENTSO-E Load Forecasts (24h & 48h MPC)

Combining hourly German weather from Open-Meteo (three hubs covering northern wind, central wind/solar/temperature, and southern solar; 2016 ERA5 + 2017–2019 archived NWP forecasts) with ENTSO-E day-ahead `DE_load_forecast` via `ExogenousFusionForecaster` brings RMSE down to **$7.59\;\text{EUR/MWh}$** while remaining complementary to bilevel KKT training:

| Model / Horizon | $\gamma$ | Test RMSE | Metric (EUR/day) | Oracle Cap. (24h / 48h) | Wilcoxon $p$ vs. MSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GRU` + Full NWP (24h) | 0.00 | **7.59** | Regret `2.744` | 87.19% / --- | --- |
| `GRU` + Full NWP (24h) | 1.00 | 8.65 | Regret `2.322` | 89.16% / --- | $3.77\times 10^{-20}$ |
| `DLinear` + Full NWP (24h) | 0.75 | 7.70 | Regret `2.351` | 89.02% / --- | $2.80\times 10^{-30}$ |
| `DLinear` + Full NWP (24h) | 1.00 | 8.99 | Regret **`2.297`** | 89.27% / --- | $2.47\times 10^{-26}$ |
| `CausalPatchTransformer` + NWP (24h) | 1.00 | 9.67 | Regret `2.438` | 88.62% / --- | $2.64\times 10^{-23}$ |
| `GRU` + Full NWP (**48h MPC**) | 0.75 | 8.04 | Profit `20.339` | 94.96% / 89.15% | $1.05\times 10^{-6}$ |
| `GRU` + Full NWP (**48h MPC**) | 1.00 | 9.51 | Profit **`20.426`** | **95.37%** / **89.53%** | $1.19\times 10^{-5}$ |
| `DLinear` + Full NWP (**48h MPC**) | 1.00 | 9.08 | Profit `20.421` | 95.35% / 89.51% | $2.17\times 10^{-4}$ |

Feature ablation on 24h `GRU` ($\gamma=0.75$): `Causal-Only (3.310)` $\to$ `+Load Forecast (3.019)` $\to$ `+Open-Meteo Weather (2.782)` $\to$ `+Full NWP+Load (2.417 EUR/day)`.

<p align="center">
  <img src="assets/fig7_nwp_exogenous.png" alt="Exogenous NWP Feature Ablation and 95.4% Oracle Profit Progression" width="90%"/>
</p>

---

## Quickstart

### 1. Install the Package
```bash
pip install -e ".[dev]"
```

### 2. Run Unit & Causality Tests + CLI Experiment
```bash
pytest -v
bilevel-storage run --config configs/de_bilevel.yaml
```

Available YAML experiment configs in [`configs/`](configs):
- [`configs/de_bilevel.yaml`](configs/de_bilevel.yaml): Single-market Germany (`MLP`, `GRU`, `LSTM`, `GRUAttn`, `DLinear`, `CausalPatchTransformer`)
- [`configs/mpc_48h.yaml`](configs/mpc_48h.yaml): 48-hour Rolling-Horizon MPC benchmark
- [`configs/multimarket.yaml`](configs/multimarket.yaml): `DE` + `DK_1` + `DK_2` cross-market pooling & zero-shot OOD evaluation

### 3. Launch Interactive Streamlit Explorer (Hugging Face Spaces Ready)
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
bilevel-energy-storage/
├── .github/workflows/ci.yml        # Ruff, mypy, and causal/KKT/feasibility pytest CI
├── app/
│   ├── README.md                   # Hugging Face Spaces metadata & instructions
│   ├── requirements.txt            # Lightweight dashboard dependencies
│   └── streamlit_app.py            # Interactive 24h QP & 48h MPC explorer
├── assets/                         # 300 DPI PDF + PNG technical figures
├── configs/                        # Reproducible YAML experiment configurations
├── docs/
│   ├── Lab6_paper_es.pdf           # Original Spanish course project report (Computational Models)
│   ├── architecture_diagram.tex    # Standalone TikZ source for the architecture diagram
│   ├── paper_en.tex                # LaTeX source for the extended English technical report
│   └── paper_en.pdf                # Compiled 6-page extended English technical report
├── results/                        # Saved JSON metrics + 2019 seed-0 demo arrays
├── src/bilevel_storage/
│   ├── cli.py                      # Package CLI entrypoint (bilevel-storage)
│   ├── config.py                   # Typed YAML dataclasses
│   ├── data/                       # OPSD + Open-Meteo NWP loaders, causal & exogenous splitters
│   ├── models/                     # MLP, GRU, LSTM, StackedLSTM, GRUAttn, DLinear, CausalPatch, RevIN+FiLM, ExogenousFusion
│   ├── optimization/               # Pre-factorized OSQP + KKT layer and 48h Rolling MPC
│   ├── training/                   # Warm-started bilevel, conditioned & exogenous trainers
│   └── viz/                        # Publication figure generation scripts
└── tests/                          # gradcheck, leakage/causality, conditioning/NWP, and QP feasibility tests
```

## License

Released under the [MIT License](LICENSE).

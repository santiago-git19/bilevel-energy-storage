---
title: Bilevel Energy Storage Arbitrage Explorer
emoji: "\U000026A1"
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.38.0
app_file: streamlit_app.py
pinned: false
license: mit
---

# Bilevel Energy Storage Arbitrage Explorer

Interactive dashboard comparing MSE-trained and end-to-end Bilevel KKT-trained forecasters (`MLP`, `GRU`, `GRUAttn`, `DLinear`, `CausalPatchTransformer`) on 2019 German day-ahead electricity prices, alongside 48-hour Rolling-Horizon Model Predictive Control (MPC) dispatch simulation.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

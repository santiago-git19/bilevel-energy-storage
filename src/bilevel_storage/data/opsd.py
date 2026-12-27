"""OPSD European electricity time-series downloader and cleaner."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

OPSD_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"

MARKET_SPECS: dict[str, dict[str, Any]] = {
    "DE": {
        "price": ("AT_price_day_ahead", "DE_LU_price_day_ahead", "2018-09-30 23:00:00+00:00"),
        "load": "DE_load_actual_entsoe_transparency",
        "wind": "DE_wind_generation_actual",
        "solar": "DE_solar_generation_actual",
        "load_forecast": "DE_load_forecast_entsoe_transparency",
    },
    "DK_1": {
        "price": "DK_1_price_day_ahead",
        "load": "DK_1_load_actual_entsoe_transparency",
        "wind": "DK_1_wind_generation_actual",
        "solar": "DK_1_solar_generation_actual",
    },
    "DK_2": {
        "price": "DK_2_price_day_ahead",
        "load": "DK_2_load_actual_entsoe_transparency",
        "wind": "DK_2_wind_generation_actual",
        "solar": "DK_2_solar_generation_actual",
    },
    "GB_GBN": {
        "price": "GB_GBN_price_day_ahead",
        "load": "GB_GBN_load_actual_entsoe_transparency",
        "wind": "GB_GBN_wind_generation_actual",
        "solar": "GB_GBN_solar_generation_actual",
    },
}


def _max_nan_run(series: pd.Series) -> int:
    is_na = series.isna().to_numpy()
    best, cur = 0, 0
    for flag in is_na:
        if flag:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _extract_market_frame(df: pd.DataFrame, market: str, full_idx: pd.DatetimeIndex) -> pd.DataFrame:
    spec = MARKET_SPECS[market]
    out = pd.DataFrame(index=df.index)
    price_spec = spec["price"]
    if isinstance(price_spec, tuple):
        pre_col, post_col, cutoff_str = price_spec
        cutoff = pd.Timestamp(cutoff_str)
        out["price"] = df[pre_col].where(df.index < cutoff, df[post_col])
    else:
        out["price"] = df[price_spec]
    out["load"] = df[spec["load"]]
    out["wind"] = df[spec["wind"]]
    out["solar"] = df[spec["solar"]]
    lf_col = spec.get("load_forecast")
    if lf_col and lf_col in df.columns:
        out["load_forecast"] = df[lf_col]
    sub = out.reindex(full_idx)
    sub.index.name = "utc_timestamp"
    return sub


def prepare_opsd_markets(
    markets: list[str],
    out_dir: str | Path,
    raw_dir: str | Path | None = None,
    start_date: str = "2016-01-01 00:00:00+00:00",
    end_date: str = "2019-12-31 23:00:00+00:00",
    max_eval_gap_hours: int = 2,
    cleanup_raw: bool = True,
) -> dict[str, Any]:
    """Download OPSD CSV, inspect and clean requested zones, and delete raw file."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_path = (Path(raw_dir) if raw_dir else out_path.parent / "raw") / "raw_opsd.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    needed_cols = {"utc_timestamp"}
    for m in markets:
        spec = MARKET_SPECS[m]
        p_spec = spec["price"]
        if isinstance(p_spec, tuple):
            needed_cols.update([p_spec[0], p_spec[1]])
        else:
            needed_cols.add(p_spec)
        needed_cols.update([spec["load"], spec["wind"], spec["solar"]])
        if "load_forecast" in spec:
            needed_cols.add(spec["load_forecast"])

    if not raw_path.exists():
        urllib.request.urlretrieve(OPSD_URL, raw_path)

    df = pd.read_csv(
        raw_path,
        usecols=lambda c: c in needed_cols,
        parse_dates=["utc_timestamp"],
        index_col="utc_timestamp",
    )
    df.index = pd.to_datetime(df.index, utc=True)

    full_idx = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="1h", tz="UTC")
    val_cutoff = pd.Timestamp("2018-07-01 00:00:00+00:00")
    report: dict[str, Any] = {"start_utc": str(full_idx[0]), "end_utc": str(full_idx[-1]), "markets": {}}

    for m in markets:
        sub = _extract_market_frame(df, m, full_idx)
        nans_raw = {c: int(sub[c].isna().sum()) for c in sub.columns}
        max_run = {c: _max_nan_run(sub[c]) for c in sub.columns}
        eval_nans = {
            c: _max_nan_run(sub.loc[val_cutoff:, c]) for c in sub.columns
        }

        cleaned = sub.interpolate(method="linear", limit=max_eval_gap_hours, limit_area="inside")
        nans_after_linear = {c: int(cleaned[c].isna().sum()) for c in cleaned.columns}

        # Seasonal lag (t-24h) imputation ONLY if missing blocks remain
        for c in cleaned.columns:
            if cleaned[c].isna().any():
                for _ in range(7):
                    if not cleaned[c].isna().any():
                        break
                    cleaned[c] = cleaned[c].fillna(cleaned[c].shift(24))
                if cleaned[c].isna().any():
                    cleaned[c] = cleaned[c].bfill()

        assert int(cleaned.isna().sum().sum()) == 0, f"Remaining NaNs in {m}"
        eval_max_gap = max(eval_nans.values())
        csv_file = out_path / f"{m.lower()}_electricity_hourly.csv"
        cleaned.to_csv(csv_file)

        report["markets"][m] = {
            "csv": str(csv_file),
            "n_hours": len(cleaned),
            "nans_raw": nans_raw,
            "max_run_raw": max_run,
            "eval_max_run_raw": eval_max_gap,
            "nans_after_linear_2h": nans_after_linear,
            "price_mean": float(cleaned["price"].mean()),
            "price_std": float(cleaned["price"].std()),
            "price_min": float(cleaned["price"].min()),
            "price_max": float(cleaned["price"].max()),
        }

    if cleanup_raw and raw_path.exists():
        raw_path.unlink()

    with open(out_path / "multimarket_stats.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report

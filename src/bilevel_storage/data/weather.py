"""Open-Meteo multi-hub German weather NWP downloader and cleaner."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

GERMAN_HUBS: dict[str, tuple[float, float]] = {
    "north": (53.55, 9.99),    # Hamburg / North wind corridor
    "central": (50.11, 8.68),  # Frankfurt central grid & load
    "south": (48.14, 11.58),   # Munich southern solar hub
}


def _fetch_openmeteo_chunk(
    url: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    variables: list[str],
    max_retries: int = 4,
) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(variables),
        "timezone": "UTC",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            payload = resp.json()["hourly"]
            df = pd.DataFrame(payload)
            df["utc_timestamp"] = pd.to_datetime(df["time"], utc=True)
            df = df.drop(columns=["time"]).set_index("utc_timestamp")
            return df
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo fetch failed for {lat},{lon} {start_date}..{end_date}: {last_err}")


def fetch_openmeteo_germany(
    out_csv: str | Path,
    stats_json: str | Path | None = None,
    start_year: int = 2016,
    end_year: int = 2019,
) -> pd.DataFrame:
    """Download 3-hub hourly German weather (2016 ERA5 archive + 2017-2019 historical NWP forecasts)."""
    variables = ["temperature_2m", "shortwave_radiation", "wind_speed_100m"]
    full_idx = pd.date_range(
        f"{start_year}-01-01 00:00:00+00:00",
        f"{end_year}-12-31 23:00:00+00:00",
        freq="1h",
        tz="UTC",
    )

    hub_frames: dict[str, pd.DataFrame] = {}
    for hub, (lat, lon) in GERMAN_HUBS.items():
        yearly_dfs = []
        for yr in range(start_year, end_year + 1):
            base_url = (
                "https://archive-api.open-meteo.com/v1/archive"
                if yr <= 2016
                else "https://historical-forecast-api.open-meteo.com/v1/forecast"
            )
            df_yr = _fetch_openmeteo_chunk(
                base_url, lat, lon, f"{yr}-01-01", f"{yr}-12-31", variables
            )
            yearly_dfs.append(df_yr)
        hub_frames[hub] = pd.concat(yearly_dfs, axis=0).sort_index()

    combined = pd.DataFrame({
        "wind_north_100m": hub_frames["north"]["wind_speed_100m"],
        "wind_central_100m": hub_frames["central"]["wind_speed_100m"],
        "solar_south": hub_frames["south"]["shortwave_radiation"],
        "solar_central": hub_frames["central"]["shortwave_radiation"],
        "temp_central": hub_frames["central"]["temperature_2m"],
    }).reindex(full_idx)
    combined.index.name = "utc_timestamp"

    raw_nans = {c: int(combined[c].isna().sum()) for c in combined.columns}
    combined = combined.interpolate(method="linear", limit=3, limit_area="inside").bfill().ffill()
    assert int(combined.isna().sum().sum()) == 0, "Remaining NaNs in Open-Meteo weather frame!"

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path)

    summary: dict[str, Any] = {
        "n_hours": len(combined),
        "start_utc": str(full_idx[0]),
        "end_utc": str(full_idx[-1]),
        "hubs": GERMAN_HUBS,
        "source_2016": "open-meteo-era5-archive",
        "source_2017_2019": "open-meteo-historical-forecast-nwp",
        "raw_nans": raw_nans,
        "means": {c: float(combined[c].mean()) for c in combined.columns},
        "stds": {c: float(combined[c].std()) for c in combined.columns},
    }
    if stats_json is not None:
        sp = Path(stats_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return combined

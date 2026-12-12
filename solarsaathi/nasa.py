"""NASA POWER client: hourly sunlight and temperature for any location.

API docs: https://power.larc.nasa.gov/docs/services/api/temporal/hourly/
No key needed. Results are cached on disk so each city is downloaded once.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

HOURLY_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "nasa_cache"
DEFAULT_YEARS = (2021, 2023)  # three full years, so seasons and year-to-year swings show

# A starter list of cities; any lat/lon works.
CITIES: dict[str, tuple[float, float]] = {
    "Ahmedabad": (23.02, 72.57), "Bengaluru": (12.97, 77.59), "Bhopal": (23.26, 77.41),
    "Bhubaneswar": (20.30, 85.82), "Chandigarh": (30.73, 76.78), "Chennai": (13.08, 80.27),
    "Dehradun": (30.32, 78.03), "Delhi": (28.61, 77.21), "Guwahati": (26.14, 91.74),
    "Hyderabad": (17.39, 78.49), "Indore": (22.72, 75.86), "Jaipur": (26.91, 75.79),
    "Jodhpur": (26.24, 73.02), "Kochi": (9.93, 76.27), "Kolkata": (22.57, 88.36),
    "Lucknow": (26.85, 80.95), "Mumbai": (19.08, 72.88), "Nagpur": (21.15, 79.09),
    "Patna": (25.59, 85.14), "Pune": (18.52, 73.86), "Raipur": (21.25, 81.63),
    "Ranchi": (23.34, 85.31), "Shimla": (31.10, 77.17), "Srinagar": (34.08, 74.80),
    "Surat": (21.17, 72.83), "Thiruvananthapuram": (8.52, 76.94), "Varanasi": (25.32, 82.97),
    "Visakhapatnam": (17.69, 83.22),
}


def _cache_path(lat: float, lon: float, start: int, end: int) -> Path:
    return CACHE_DIR / f"hourly_{lat:.2f}_{lon:.2f}_{start}_{end}.csv"


def fetch_hourly(lat: float, lon: float, years: tuple[int, int] = DEFAULT_YEARS,
                 timeout: int = 120) -> pd.DataFrame:
    """Hourly GHI (W/m^2) and 2 m air temperature (deg C), in local solar time.

    Returns columns: time, ghi_wm2, temp_c.
    """
    start, end = years
    path = _cache_path(lat, lon, start, end)
    if path.exists():
        return pd.read_csv(path, parse_dates=["time"])

    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M",
        "community": "RE",
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start": f"{start}0101",
        "end": f"{end}1231",
        "format": "JSON",
        "time-standard": "LST",
    }
    resp = requests.get(HOURLY_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    try:
        p = payload["properties"]["parameter"]
    except KeyError as exc:
        raise RuntimeError(f"Unexpected NASA POWER response: {json.dumps(payload)[:300]}") from exc

    ghi, t2m = p["ALLSKY_SFC_SW_DWN"], p["T2M"]
    df = pd.DataFrame({"key": list(ghi.keys()),
                       "ghi_wm2": list(ghi.values()),
                       "temp_c": [t2m.get(k) for k in ghi]})
    df["time"] = pd.to_datetime(df["key"], format="%Y%m%d%H")
    df = df.drop(columns="key")
    # NASA marks missing values with -999.
    df = df.replace(-999.0, pd.NA).dropna().astype({"ghi_wm2": float, "temp_c": float})
    df["ghi_wm2"] = df["ghi_wm2"].clip(lower=0)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df[["time", "ghi_wm2", "temp_c"]].to_csv(path, index=False)
    return df[["time", "ghi_wm2", "temp_c"]]

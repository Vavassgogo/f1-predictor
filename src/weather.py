"""
Weather.

Two things matter for a race: whether it is going to be wet, and which drivers
cope well when it is. Rain is an equalizer, so a wet forecast widens the spread of
plausible results; and some drivers have a real edge in the wet that only shows up
when it actually rains.

This module covers both. `race_weather_forecast` pulls the forecast (or the
recorded conditions, for a past race) for a circuit and date from Open-Meteo, which
is free and needs no API key. `wet_skill` turns a history of wet/dry results into a
per-driver wet-weather rating. `wet_tau_multiplier` maps a wet probability onto a
simulation-temperature multiplier, the same lever the track-overtaking layer uses.

Everything that touches the network is best-effort: any failure (offline, circuit
not in the table, a date beyond the forecast horizon) returns an "unavailable"
result and the model simply carries on without a weather term.
"""

from __future__ import annotations

import datetime as _dt
import json as _json
import urllib.parse as _url
import urllib.request as _req
from dataclasses import dataclass

import numpy as np
import pandas as pd

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Circuit coordinates (latitude, longitude) keyed by Jolpica/Ergast circuitId, for
# the current calendar. Used to query the weather APIs; circuits not listed here
# simply get no weather term. "montreal" is kept as an alias for the sample data.
CIRCUIT_COORDS: dict[str, tuple[float, float]] = {
    "albert_park": (-37.8497, 144.968), "shanghai": (31.3389, 121.2200),
    "suzuka": (34.8431, 136.5410), "bahrain": (26.0325, 50.5106),
    "jeddah": (21.6319, 39.1044), "miami": (25.9581, -80.2389),
    "imola": (44.3439, 11.7167), "monaco": (43.7347, 7.42056),
    "catalunya": (41.5700, 2.26111), "villeneuve": (45.5000, -73.5228),
    "montreal": (45.5000, -73.5228), "red_bull_ring": (47.2197, 14.7647),
    "silverstone": (52.0786, -1.01694), "hungaroring": (47.5789, 19.2486),
    "spa": (50.4372, 5.97139), "zandvoort": (52.3888, 4.54092),
    "monza": (45.6156, 9.28111), "baku": (40.3725, 49.8533),
    "marina_bay": (1.2914, 103.864), "americas": (30.1328, -97.6411),
    "rodriguez": (19.4042, -99.0907), "interlagos": (-23.7036, -46.6997),
    "vegas": (36.1147, -115.173), "losail": (25.4900, 51.4542),
    "yas_marina": (24.4672, 54.6031),
}


@dataclass
class WeatherForecast:
    available: bool
    wet_prob: float = 0.0          # 0..1 chance the session is wet
    temp_c: float | None = None
    wind_kmh: float | None = None
    summary: str = "weather unavailable"
    source: str = "unavailable"    # "forecast", "historical", or "unavailable"


def _unavailable(reason: str) -> WeatherForecast:
    return WeatherForecast(available=False, summary=reason, source="unavailable")


def _get_json(base: str, params: dict, timeout: float) -> dict:
    url = base + "?" + _url.urlencode(params)
    with _req.urlopen(url, timeout=timeout) as r:   # noqa: S310 (fixed hosts)
        return _json.loads(r.read().decode("utf-8"))


def race_weather_forecast(circuit_id: str | None, date_str: str | None,
                          timeout: float = 6.0) -> WeatherForecast:
    """
    Forecast (future race) or recorded conditions (past race) for a circuit/date.

    Uses the Open-Meteo forecast API within its ~16-day horizon, and the historical
    archive for dates well in the past. Returns an unavailable result on any
    problem so callers never have to handle exceptions.
    """
    coords = CIRCUIT_COORDS.get(str(circuit_id))
    if coords is None:
        return _unavailable("no coordinates for this circuit")
    if not date_str:
        return _unavailable("no race date to look up")
    try:
        race_date = _dt.date.fromisoformat(str(date_str)[:10])
    except ValueError:
        return _unavailable("unrecognised race date")

    lat, lon = coords
    delta = (race_date - _dt.date.today()).days
    try:
        if delta < -5:
            data = _get_json(ARCHIVE_URL, {
                "latitude": lat, "longitude": lon, "timezone": "auto",
                "start_date": race_date.isoformat(), "end_date": race_date.isoformat(),
                "daily": "precipitation_sum,temperature_2m_max,wind_speed_10m_max",
            }, timeout)
            daily = data.get("daily", {})
            precip = (daily.get("precipitation_sum") or [None])[0]
            if precip is None:
                return _unavailable("no archived weather for this date")
            wet = float(min(precip / 3.0, 1.0))   # ~3 mm of rain -> clearly wet
            source = "historical"
        elif delta > 16:
            return _unavailable("race is beyond the 16-day forecast horizon")
        else:
            data = _get_json(FORECAST_URL, {
                "latitude": lat, "longitude": lon, "timezone": "auto",
                "start_date": race_date.isoformat(), "end_date": race_date.isoformat(),
                "daily": "precipitation_probability_max,temperature_2m_max,wind_speed_10m_max",
            }, timeout)
            daily = data.get("daily", {})
            pp = (daily.get("precipitation_probability_max") or [None])[0]
            if pp is None:
                return _unavailable("no forecast for this date")
            wet = float(pp) / 100.0
            source = "forecast"

        temp = (daily.get("temperature_2m_max") or [None])[0]
        wind = (daily.get("wind_speed_10m_max") or [None])[0]
        band = ("wet" if wet >= 0.6 else "showers possible" if wet >= 0.3 else "dry")
        bits = [f"{band} ({wet * 100:.0f}% rain)"]
        if temp is not None:
            bits.append(f"{float(temp):.0f}°C")
        if wind is not None:
            bits.append(f"wind {float(wind):.0f} km/h")
        return WeatherForecast(
            available=True, wet_prob=round(wet, 3),
            temp_c=(round(float(temp), 1) if temp is not None else None),
            wind_kmh=(round(float(wind), 1) if wind is not None else None),
            summary=", ".join(bits), source=source)
    except Exception as exc:                     # network, parse, anything
        return _unavailable(f"weather lookup failed ({type(exc).__name__})")


def wet_tau_multiplier(wet_prob: float, cfg) -> float:
    """Rain widens the field, so a wet race scales the temperature up (never down)."""
    wet_prob = float(max(0.0, min(1.0, wet_prob)))
    return 1.0 + cfg.weather_tau_max_boost * wet_prob


def wet_skill(results: pd.DataFrame, drivers: list[str], cfg) -> dict[str, float]:
    """
    Per-driver wet-weather rating, z-scored and sign-flipped (higher = better in
    the wet). Built from a `wet` column (1 = wet race) by comparing each driver's
    mean finishing position in the wet against the dry, shrunk by how many wet
    races they have so a single lucky wet result does not dominate. Drivers without
    enough wet races, or any data with no `wet` column, get a neutral 0.
    """
    if "wet" not in results.columns or "position" not in results.columns:
        return {d: 0.0 for d in drivers}
    df = results
    wet_races = df[df["wet"] == 1]
    dry_races = df[df["wet"] == 0]
    if wet_races.empty or dry_races.empty:
        return {d: 0.0 for d in drivers}

    raw: dict[str, float] = {}
    for d in drivers:
        w = wet_races[wet_races["driver"] == d]["position"]
        dry = dry_races[dry_races["driver"] == d]["position"]
        if len(w) >= cfg.wet_min_samples and len(dry) >= 1:
            delta = float(dry.mean() - w.mean())          # >0 => better in the wet
            shrink = len(w) / (len(w) + cfg.wet_prior_races)
            raw[d] = delta * shrink

    if not raw:
        return {d: 0.0 for d in drivers}
    vals = np.array(list(raw.values()), dtype=float)
    mu, sd = vals.mean(), vals.std()
    if sd < 1e-9:
        return {d: 0.0 for d in drivers}
    z = {k: (v - mu) / sd for k, v in raw.items()}
    return {d: z.get(d, 0.0) for d in drivers}

"""Daily weather for a trip, from the free Open-Meteo API (no key needed).

Open-Meteo forecasts about two weeks ahead. For dates beyond that, the tool
returns the actual weather on the same calendar dates one year earlier (from
the Open-Meteo archive) and labels it clearly as such, because that is a better
guide to the season than a blank.

Responses are cached on disk. If the network is down, a stale cached answer is
used when there is one; otherwise the affected days are marked "unavailable"
and the rest of the plan carries on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import requests

from .. import config
from ..data_loader import resolve_city
from ..exceptions import WeatherServiceError
from ..schemas import DayWeather
from ..utils import date_range, same_day_last_year

logger = logging.getLogger(__name__)

# WMO weather interpretation codes, as used by Open-Meteo.
WMO_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    56: "Freezing drizzle",
    57: "Heavy freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Rain showers",
    82: "Violent rain showers",
    85: "Light snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Severe thunderstorm with hail",
}

FORECAST_VARIABLES = (
    "weather_code,temperature_2m_max,temperature_2m_min,"
    "precipitation_sum,precipitation_probability_max,wind_speed_10m_max"
)
ARCHIVE_VARIABLES = (
    "weather_code,temperature_2m_max,temperature_2m_min,"
    "precipitation_sum,wind_speed_10m_max"
)


def describe_weather_code(code: Optional[float]) -> str:
    if code is None:
        return "Conditions unknown"
    return WMO_DESCRIPTIONS.get(int(code), "Mixed conditions")


# --------------------------------------------------------------------------
# HTTP with retries and a small on-disk cache
# --------------------------------------------------------------------------


def _http_get_json(url: str, params: dict) -> dict:
    """One GET request, retried a few times. Raises WeatherServiceError if every attempt fails."""
    last_error = "unknown error"
    for attempt in range(1, config.HTTP_RETRIES + 1):
        try:
            response = requests.get(
                url, params=params, timeout=config.HTTP_TIMEOUT_SECONDS
            )
            if response.status_code == 400:
                # The API explains what is wrong; retrying the same request will not help.
                try:
                    reason = response.json().get("reason", "bad request")
                except ValueError:
                    reason = "bad request"
                raise WeatherServiceError(f"Open-Meteo rejected the request: {reason}")
            response.raise_for_status()
            return response.json()
        except WeatherServiceError:
            raise
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)
            logger.warning(
                "Weather request failed (attempt %d/%d): %s",
                attempt,
                config.HTTP_RETRIES,
                exc,
            )
            if attempt < config.HTTP_RETRIES:
                time.sleep(0.6 * attempt)
    raise WeatherServiceError(f"Could not reach the weather service ({last_error}).")


def _cache_path(url: str, params: dict) -> Path:
    raw = json.dumps([url, sorted(params.items())], default=str)
    return (
        config.CACHE_DIR
        / f"weather_{hashlib.sha256(raw.encode()).hexdigest()[:24]}.json"
    )


def _cached_get(url: str, params: dict, ttl: int) -> dict:
    path = _cache_path(url, params)
    cached = None
    try:
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cached = None

    if cached and time.time() - cached.get("saved_at", 0) < ttl:
        return cached["payload"]
    try:
        payload = _http_get_json(url, params)
    except WeatherServiceError:
        if cached:
            logger.info("Weather service unavailable, using a stale cached response.")
            return cached["payload"]
        raise
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"saved_at": time.time(), "payload": payload}), encoding="utf-8"
        )
    except OSError:
        pass  # a read-only folder should never break planning
    return payload


# --------------------------------------------------------------------------
# Turning API responses into DayWeather
# --------------------------------------------------------------------------


def build_advisory(
    condition: str,
    temp_max: Optional[float],
    temp_min: Optional[float],
    rain_prob: Optional[int],
    rain_mm: Optional[float],
    wind: Optional[float],
) -> str:
    """One practical sentence for the day."""
    lowered = condition.lower()
    if "thunder" in lowered:
        return "Thunderstorms possible: keep the day flexible and prefer indoor sights."
    if "snow" in lowered:
        return "Snow expected: pack warm layers and allow extra time for travel."
    if (
        (rain_prob or 0) >= 60
        or (rain_mm or 0) >= 5
        or any(w in lowered for w in ("rain", "drizzle", "shower"))
    ):
        return "Rain likely: carry an umbrella and lean towards indoor sights."
    if temp_max is not None and temp_max >= 37:
        return "Very hot: keep outdoor sights for early morning or late afternoon and drink plenty of water."
    if temp_max is not None and temp_max >= 33:
        return "Warm afternoon: plan a midday break and carry water."
    if temp_min is not None and temp_min <= 6:
        return "Cold mornings and nights: bring warm layers."
    if temp_max is not None and temp_max <= 16:
        return "Cool day: a jacket will be useful."
    if wind is not None and wind >= 35:
        return "Windy: water sports and boat rides may be restricted."
    return "Comfortable conditions for sightseeing."


def _at(values: list, index: int):
    return values[index] if index < len(values) else None


def _parse_daily(
    payload: dict, source: str, remap: Optional[dict[date, date]] = None
) -> dict[date, DayWeather]:
    """Read Open-Meteo's column-oriented 'daily' block into one DayWeather per date.

    remap translates the dates in the response back to the trip dates (used when
    last year's weather stands in for a date too far ahead to forecast).
    """
    daily = payload.get("daily") or {}
    times = daily.get("time") or []
    out: dict[date, DayWeather] = {}
    for i, iso in enumerate(times):
        response_day = date.fromisoformat(iso)
        trip_day = remap.get(response_day, response_day) if remap else response_day
        code = _at(daily.get("weather_code") or [], i)
        t_max = _at(daily.get("temperature_2m_max") or [], i)
        t_min = _at(daily.get("temperature_2m_min") or [], i)
        rain_mm = _at(daily.get("precipitation_sum") or [], i)
        rain_prob = _at(daily.get("precipitation_probability_max") or [], i)
        wind = _at(daily.get("wind_speed_10m_max") or [], i)
        condition = describe_weather_code(code)
        out[trip_day] = DayWeather(
            date=trip_day,
            condition=condition,
            temp_max_c=None if t_max is None else round(t_max, 1),
            temp_min_c=None if t_min is None else round(t_min, 1),
            rain_probability_pct=None if rain_prob is None else int(rain_prob),
            rain_mm=None if rain_mm is None else round(rain_mm, 1),
            wind_kmh=None if wind is None else round(wind, 1),
            source=source,
            advisory=build_advisory(condition, t_max, t_min, rain_prob, rain_mm, wind),
        )
    return out


def _unavailable(day: date) -> DayWeather:
    return DayWeather(
        date=day,
        condition="Weather data unavailable",
        source="unavailable",
        advisory="Check a live forecast closer to the date.",
    )


def _fetch_forecast(lat: float, lon: float, days: list[date]) -> dict[date, DayWeather]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": FORECAST_VARIABLES,
        "timezone": "auto",
        "start_date": min(days).isoformat(),
        "end_date": max(days).isoformat(),
    }
    payload = _cached_get(config.FORECAST_URL, params, config.FORECAST_CACHE_TTL)
    return _parse_daily(payload, "forecast")


def _fetch_last_year(
    lat: float, lon: float, days: list[date]
) -> dict[date, DayWeather]:
    remap = {same_day_last_year(d): d for d in days}
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ARCHIVE_VARIABLES,
        "timezone": "auto",
        "start_date": min(remap).isoformat(),
        "end_date": max(remap).isoformat(),
    }
    payload = _cached_get(config.ARCHIVE_URL, params, config.ARCHIVE_CACHE_TTL)
    found = _parse_daily(payload, "last_year_same_dates", remap)
    return {d: w for d, w in found.items() if d in set(days)}


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def get_weather(
    city: str, start_date: date, num_days: int, today: Optional[date] = None
) -> list[DayWeather]:
    """One DayWeather per trip day. Never raises for network problems: those days come back 'unavailable'."""
    city_obj = resolve_city(city)
    today = today or date.today()
    horizon_end = today + timedelta(days=config.FORECAST_HORIZON_DAYS - 1)
    days = date_range(start_date, num_days)

    forecastable = [d for d in days if today <= d <= horizon_end]
    historical = [d for d in days if d not in forecastable]

    found: dict[date, DayWeather] = {}
    for group, fetch in (
        (forecastable, _fetch_forecast),
        (historical, _fetch_last_year),
    ):
        if not group:
            continue
        try:
            found.update(fetch(city_obj.latitude, city_obj.longitude, group))
        except (WeatherServiceError, ValueError, KeyError) as exc:
            logger.warning("Weather unavailable for %s: %s", city_obj.name, exc)
    return [found.get(d) or _unavailable(d) for d in days]


def find_weather(city: str, start_date: date, num_days: int) -> dict:
    """Weather as a plain dict, shaped for the language model to read."""
    city_obj = resolve_city(city)
    days = get_weather(city, start_date, num_days)
    sources = {d.source for d in days}
    notes = []
    if "last_year_same_dates" in sources:
        notes.append(
            "Some dates are beyond the forecast range, so those days show the actual "
            "weather on the same dates last year as a guide to the season."
        )
    if "unavailable" in sources:
        notes.append(
            "Weather data could not be fetched for some days. Plan flexibly for those days."
        )
    return {
        "city": city_obj.name,
        "best_season": city_obj.best_season,
        "days": [d.model_dump(mode="json") for d in days],
        "notes": notes,
    }

"""Shared fixtures. No test is allowed to touch the real network or the real cache folder."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from travel_agent import config  # noqa: E402
from travel_agent.exceptions import WeatherServiceError  # noqa: E402
from travel_agent.tools import weather  # noqa: E402

# The real HTTP function, kept so a test can exercise it with a mocked `requests`.
ORIGINAL_HTTP_GET_JSON = weather._http_get_json


def fake_open_meteo(url: str, params: dict) -> dict:
    """A believable Open-Meteo response for whatever dates were asked for."""
    start = dt.date.fromisoformat(params["start_date"])
    end = dt.date.fromisoformat(params["end_date"])
    n = (end - start).days + 1
    cycle = [1, 2, 61, 0, 3, 80, 95]
    daily = {
        "time": [(start + dt.timedelta(days=i)).isoformat() for i in range(n)],
        "weather_code": [cycle[i % 7] for i in range(n)],
        "temperature_2m_max": [31.2 - (i % 3) for i in range(n)],
        "temperature_2m_min": [22.0] * n,
        "precipitation_sum": [0.0, 0.0, 6.2, 0.0, 0.0, 1.0, 12.0][:n]
        + [0.0] * max(0, n - 7),
        "wind_speed_10m_max": [14.0] * n,
    }
    if "archive" not in url:
        daily["precipitation_probability_max"] = [5, 10, 80, 0, 20, 40, 90][:n] + [
            0
        ] * max(0, n - 7)
    return {"daily": daily}


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    """Cache in a temp folder, and the network off unless a test switches the fake on."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")

    def offline(url, params):
        raise WeatherServiceError("network disabled in tests")

    monkeypatch.setattr(weather, "_http_get_json", offline)


@pytest.fixture
def online_weather(monkeypatch):
    """Switch on a fake weather service."""
    monkeypatch.setattr(weather, "_http_get_json", fake_open_meteo)


@pytest.fixture
def next_week() -> dt.date:
    return dt.date.today() + dt.timedelta(days=7)

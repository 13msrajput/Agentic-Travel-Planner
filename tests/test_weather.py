"""Weather: parsing, the forecast horizon, graceful failure and caching."""

import datetime as dt
import json
import time
from unittest import mock

import pytest
import requests
from conftest import ORIGINAL_HTTP_GET_JSON, fake_open_meteo

from travel_agent import config
from travel_agent.exceptions import WeatherServiceError
from travel_agent.tools import weather

TODAY = dt.date(2026, 11, 7)


def test_forecast_days_are_parsed(online_weather):
    days = weather.get_weather("Goa", TODAY + dt.timedelta(days=3), 3, today=TODAY)
    assert [d.source for d in days] == ["forecast"] * 3
    assert (
        days[0].condition == "Mainly clear"
        and days[0].temp_max_c == 31.2
        and days[0].rain_probability_pct == 5
    )
    assert days[2].condition == "Light rain" and "umbrella" in days[2].advisory.lower()


def test_dates_beyond_the_forecast_use_last_years_weather(online_weather):
    calls = []

    def spy(url, params):
        calls.append((url, params))
        return fake_open_meteo(url, params)

    with mock.patch.object(weather, "_http_get_json", side_effect=spy):
        far = TODAY + dt.timedelta(days=60)
        days = weather.get_weather("Goa", far, 2, today=TODAY)
    assert [d.source for d in days] == ["last_year_same_dates"] * 2
    assert [d.date for d in days] == [
        far,
        far + dt.timedelta(days=1),
    ]  # reported on the trip dates
    url, params = calls[0]
    assert (
        url == config.ARCHIVE_URL
        and params["start_date"] == (far - dt.timedelta(days=365)).isoformat()
    )


def test_a_trip_that_straddles_the_horizon_mixes_both_sources(online_weather):
    start = TODAY + dt.timedelta(
        days=config.FORECAST_HORIZON_DAYS - 2
    )  # last two forecastable days
    days = weather.get_weather("Goa", start, 4, today=TODAY)
    assert [d.source for d in days] == [
        "forecast",
        "forecast",
        "last_year_same_dates",
        "last_year_same_dates",
    ]


def test_network_failure_marks_days_unavailable_instead_of_raising():
    days = weather.get_weather("Goa", TODAY + dt.timedelta(days=2), 3, today=TODAY)
    assert len(days) == 3 and all(d.source == "unavailable" for d in days)
    assert "unavailable" in days[0].condition.lower()


def test_advisories():
    assert "Rain likely" in weather.build_advisory("Rain", 28, 22, 80, 6, 10)
    assert "Very hot" in weather.build_advisory("Clear sky", 40, 28, 0, 0, 10)
    assert "warm layers" in weather.build_advisory("Clear sky", 12, 2, 0, 0, 10)
    assert "Thunderstorms" in weather.build_advisory("Thunderstorm", 30, 24, 90, 12, 20)
    assert "Comfortable" in weather.build_advisory("Clear sky", 26, 18, 0, 0, 8)


def test_responses_are_cached_on_disk(monkeypatch):
    calls = []

    def spy(url, params):
        calls.append(1)
        return fake_open_meteo(url, params)

    monkeypatch.setattr(weather, "_http_get_json", spy)
    weather.get_weather("Goa", TODAY + dt.timedelta(days=2), 3, today=TODAY)
    weather.get_weather("Goa", TODAY + dt.timedelta(days=2), 3, today=TODAY)
    assert len(calls) == 1


def test_stale_cache_is_used_when_the_service_is_down(monkeypatch):
    params = {
        "latitude": 1,
        "longitude": 2,
        "start_date": "2026-11-09",
        "end_date": "2026-11-09",
    }
    path = weather._cache_path(config.FORECAST_URL, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"saved_at": time.time() - 10 * 3600, "payload": {"marker": "stale"}}
        )
    )
    # expired (older than the TTL), and the network is off by default in tests
    assert weather._cached_get(config.FORECAST_URL, params, ttl=3600) == {
        "marker": "stale"
    }


def test_http_helper_retries_then_gives_up(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    attempts = []

    def failing(url, params, timeout):
        attempts.append(1)
        raise requests.ConnectionError("no route")

    monkeypatch.setattr(requests, "get", failing)
    with pytest.raises(WeatherServiceError):
        ORIGINAL_HTTP_GET_JSON("http://x", {})
    assert len(attempts) == config.HTTP_RETRIES


def test_http_helper_does_not_retry_a_rejected_request(monkeypatch):
    attempts = []

    class Bad:
        status_code = 400

        def json(self):
            return {"error": True, "reason": "Date is out of range"}

    def get(url, params, timeout):
        attempts.append(1)
        return Bad()

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(WeatherServiceError) as error:
        ORIGINAL_HTTP_GET_JSON("http://x", {})
    assert "out of range" in str(error.value) and len(attempts) == 1

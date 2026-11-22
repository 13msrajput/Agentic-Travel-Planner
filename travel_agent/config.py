"""Central settings: paths, trip limits, cost assumptions and LLM provider defaults.

Anything you might want to tweak lives here so the rest of the code stays free
of magic numbers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# A .env file next to app.py is optional. Real environment variables always win.
load_dotenv(PROJECT_ROOT / ".env")

# Point TRAVEL_DATA_DIR at another folder to run the app on a different set of JSON files.
DATA_DIR = Path(os.getenv("TRAVEL_DATA_DIR", PROJECT_ROOT / "data"))
CACHE_DIR = PROJECT_ROOT / ".cache"

# --------------------------------------------------------------------------
# Trip limits (the project brief asks for 3 to 7 day itineraries)
# --------------------------------------------------------------------------
MIN_TRIP_DAYS = 3
MAX_TRIP_DAYS = 7
MAX_TRAVELLERS = 8
ROOM_OCCUPANCY = 2  # people per room when working out how many rooms to book

TRAVEL_STYLES = ("budget", "comfort", "luxury")

# --------------------------------------------------------------------------
# Cost assumptions
# --------------------------------------------------------------------------
# Food and local transport per person per day, in rupees.
DAILY_LOCAL_SPEND = {"budget": 1200, "comfort": 2200, "luxury": 4500}

# Hotel star bands that suit each travel style (inclusive).
STYLE_STAR_BANDS = {"budget": (2, 3), "comfort": (3, 4), "luxury": (5, 5)}

# --------------------------------------------------------------------------
# Itinerary planning
# --------------------------------------------------------------------------
SIGHTSEEING_HOURS_PER_DAY = 8.0  # usable sightseeing time on a full day, lunch excluded
FIRST_DAY_HOURS = 5.0  # default when the arrival time is not known
LAST_DAY_HOURS = 4.0  # default when the departure time is not known
LOCAL_HOP_HOURS = 0.4  # allowance for getting between nearby sights
NEARBY_RADIUS_KM = 12.0  # beyond this a sight counts as an excursion
EXCURSION_SPEED_KMH = 40.0  # average road speed for excursions

# --------------------------------------------------------------------------
# Weather (Open-Meteo, no API key needed)
# --------------------------------------------------------------------------
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_HORIZON_DAYS = 16  # today plus the next 15 days
HTTP_TIMEOUT_SECONDS = 5
HTTP_RETRIES = 2
FORECAST_CACHE_TTL = 3 * 60 * 60  # seconds
ARCHIVE_CACHE_TTL = 30 * 24 * 60 * 60  # historical data does not change

# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
AGENT_RECURSION_LIMIT = 40
RULE_BASED = "rule_based"

# Two ways of using a language model:
#   fast  - the tools run in code and the model is called once to choose and write (seconds)
#   agent - the model decides which tool to call and when, step by step (slower, more autonomous)
FAST_MODE = "fast"
AGENT_MODE = "agent"
FAST_MODEL_TIMEOUT = (
    30  # seconds; in fast mode a slow or throttled provider triggers the fallback
)
AGENT_MODEL_TIMEOUT = 90
WEATHER_WAIT_SECONDS = 4  # how long fast mode waits for weather before asking the model
FAST_FLIGHT_CHOICES = 4  # options shown to the model per journey
FAST_HOTEL_CHOICES = 5


@dataclass(frozen=True)
class ProviderInfo:
    """Everything needed to build a chat model for one provider."""

    label: str
    env_key: str
    default_model: str
    package: str


# Model names move quickly. These defaults were current when the project was
# built; change them in the sidebar or in .env if your account uses others.
PROVIDERS: dict[str, ProviderInfo] = {
    "openai": ProviderInfo(
        "OpenAI", "OPENAI_API_KEY", "gpt-5.4-mini", "langchain-openai"
    ),
    "google": ProviderInfo(
        "Google Gemini",
        "GOOGLE_API_KEY",
        "gemini-flash-latest",
        "langchain-google-genai",
    ),
    "groq": ProviderInfo(
        "Groq", "GROQ_API_KEY", "openai/gpt-oss-120b", "langchain-groq"
    ),
    "anthropic": ProviderInfo(
        "Anthropic", "ANTHROPIC_API_KEY", "claude-haiku-5-5", "langchain-anthropic"
    ),
}


def default_model_for(provider: str) -> str:
    """Model name from the environment (e.g. OPENAI_MODEL) or the built-in default."""
    info = PROVIDERS[provider]
    return os.getenv(f"{provider.upper()}_MODEL", info.default_model)

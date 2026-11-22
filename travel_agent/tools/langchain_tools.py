"""LangChain tool wrappers.

Each tool is a thin layer over a plain function in this package:

    * it validates the arguments the language model supplies (pydantic schemas),
    * calls the plain function,
    * and always returns a JSON string. Failures come back as {"error": "..."}
      instead of exceptions, so the agent can read the message and try again.

The description text is what the model reads when deciding which tool to call, so
it is written for the model, not for people.
"""

from __future__ import annotations

import json
import logging
from typing import Callable, Literal, Optional

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from .. import config
from ..data_loader import supported_cities
from ..exceptions import TravelPlannerError
from ..utils import parse_date
from . import budget, flights, hotels, places, weather

logger = logging.getLogger(__name__)


def _run(action: Callable[[], dict]) -> str:
    """Run a tool body and turn the result, or any failure, into a JSON string."""
    try:
        return json.dumps(action(), ensure_ascii=False)
    except (TravelPlannerError, ValueError) as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    except (
        Exception
    ) as exc:  # noqa: BLE001 - a bug inside a tool must never crash the agent loop
        logger.exception("Tool failed unexpectedly")
        return json.dumps({"error": f"Unexpected error: {type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------
# Input schemas
# --------------------------------------------------------------------------


class FlightSearchInput(BaseModel):
    source: str = Field(description="Departure city, for example 'Delhi'")
    destination: str = Field(description="Arrival city, for example 'Goa'")
    travel_date: str = Field(description="Date of travel as YYYY-MM-DD")
    sort_by: Literal["best_value", "cheapest", "fastest"] = Field(
        default="best_value", description="How to rank the results"
    )
    max_price_per_person: Optional[int] = Field(
        default=None, description="Optional fare ceiling in rupees, per person, one way"
    )


class HotelSearchInput(BaseModel):
    city: str = Field(description="City to stay in")
    min_stars: Optional[int] = Field(
        default=None, description="Minimum star category, 1 to 5"
    )
    max_stars: Optional[int] = Field(
        default=None, description="Maximum star category, 1 to 5"
    )
    min_rating: Optional[float] = Field(
        default=None, description="Minimum guest rating, out of 5"
    )
    max_price_per_night: Optional[int] = Field(
        default=None, description="Nightly price ceiling in rupees per room"
    )
    amenities: Optional[list[str]] = Field(
        default=None, description="Required amenities such as 'pool' or 'beach'"
    )
    sort_by: Literal["best_value", "cheapest", "rating", "stars"] = Field(
        default="best_value"
    )
    nights: Optional[int] = Field(
        default=None, description="Number of nights, to include the total stay cost"
    )
    rooms: int = Field(default=1, description="Number of rooms, used with nights")


class PlaceSearchInput(BaseModel):
    city: str = Field(description="City to find attractions in")
    interests: Optional[list[str]] = Field(
        default=None,
        description="Traveller interests such as 'beaches', 'heritage', 'food', 'adventure'",
    )
    min_rating: float = Field(
        default=0.0, description="Minimum visitor rating, out of 5"
    )
    max_entry_fee: Optional[int] = Field(
        default=None, description="Maximum entry fee in rupees per person"
    )
    limit: int = Field(default=12, description="How many attractions to return")


class DayGroupInput(BaseModel):
    city: str = Field(description="Destination city")
    num_days: int = Field(description="Number of days in the trip")
    interests: Optional[list[str]] = Field(
        default=None, description="Traveller interests"
    )
    first_day_hours: float = Field(
        default=config.FIRST_DAY_HOURS,
        description="Hours available for sightseeing on arrival day. Use less if the flight lands late.",
    )
    last_day_hours: float = Field(
        default=config.LAST_DAY_HOURS,
        description="Hours available on the last day. Use less if the return flight leaves early.",
    )


class WeatherInput(BaseModel):
    city: str = Field(description="Destination city")
    start_date: str = Field(description="First day of the trip as YYYY-MM-DD")
    num_days: int = Field(description="Number of days to cover")


class BudgetInput(BaseModel):
    outbound_flight_id: str = Field(
        description="option_id of the outbound flight from search_flights"
    )
    hotel_id: str = Field(description="hotel_id from recommend_hotels")
    num_days: int = Field(description="Number of days in the trip")
    travellers: int = Field(description="Number of travellers")
    travel_style: Literal["budget", "comfort", "luxury"] = Field(default="comfort")
    return_flight_id: Optional[str] = Field(
        default=None, description="option_id of the return flight, if any"
    )
    place_ids: Optional[list[str]] = Field(
        default=None,
        description="place_ids planned for the whole trip, to price entry tickets",
    )
    budget_inr: Optional[int] = Field(
        default=None, description="The traveller's total budget in rupees, if given"
    )


# --------------------------------------------------------------------------
# Tools
#
# The description= text is what the model reads when it decides which tool to
# call, so it says what the tool returns and when to use it.
# --------------------------------------------------------------------------


@tool(
    "list_supported_cities",
    description=(
        "List every city the flight, hotel and attraction datasets cover. "
        "Call this first if you are unsure a city is supported."
    ),
)
def list_supported_cities_tool() -> str:
    return _run(lambda: {"cities": supported_cities()})


@tool(
    "search_flights",
    args_schema=FlightSearchInput,
    description=(
        "Search flights between two cities on a date. Returns up to five options with an option_id, airline, "
        "times, duration, stops and a per-person one-way fare, each tagged cheapest, fastest or best_value. "
        "Falls back to one-stop connections when there is no direct flight. Call it once for the outbound "
        "journey and once for the return journey."
    ),
)
def search_flights_tool(
    source: str,
    destination: str,
    travel_date: str,
    sort_by: str = "best_value",
    max_price_per_person: Optional[int] = None,
) -> str:
    return _run(
        lambda: flights.find_flights(
            source, destination, parse_date(travel_date), sort_by, max_price_per_person
        )
    )


@tool(
    "recommend_hotels",
    args_schema=HotelSearchInput,
    description=(
        "Find hotels in a city, ranked by value for money by default. Returns hotel_id, star category, guest "
        "rating, nightly price per room and amenities. Pass nights and rooms to also get the total stay cost."
    ),
)
def recommend_hotels_tool(
    city: str,
    min_stars: Optional[int] = None,
    max_stars: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_price_per_night: Optional[int] = None,
    amenities: Optional[list[str]] = None,
    sort_by: str = "best_value",
    nights: Optional[int] = None,
    rooms: int = 1,
) -> str:
    return _run(
        lambda: hotels.find_hotels(
            city,
            min_stars,
            max_stars,
            min_rating,
            max_price_per_night,
            amenities,
            sort_by,
            nights=nights,
            rooms=rooms,
        )
    )


@tool(
    "discover_places",
    args_schema=PlaceSearchInput,
    description=(
        "List attractions in a city ranked by rating and by how well they match the traveller's interests. "
        "Returns place_id, category, rating, visit duration, entry fee, best time of day and a short description."
    ),
)
def discover_places_tool(
    city: str,
    interests: Optional[list[str]] = None,
    min_rating: float = 0.0,
    max_entry_fee: Optional[int] = None,
    limit: int = 12,
) -> str:
    return _run(
        lambda: places.find_places(city, interests, min_rating, max_entry_fee, limit)
    )


@tool(
    "group_places_by_day",
    args_schema=DayGroupInput,
    description=(
        "Split the best attractions into one geographically compact group per day, in visiting order, with "
        "arrival and departure days kept shorter. Use the result as the backbone of the itinerary and adapt "
        "it to the weather."
    ),
)
def group_places_by_day_tool(
    city: str,
    num_days: int,
    interests: Optional[list[str]] = None,
    first_day_hours: float = config.FIRST_DAY_HOURS,
    last_day_hours: float = config.LAST_DAY_HOURS,
) -> str:
    return _run(
        lambda: places.find_day_groups(
            city, num_days, interests, first_day_hours, last_day_hours
        )
    )


@tool(
    "get_weather_forecast",
    args_schema=WeatherInput,
    description=(
        "Get the daily weather for the trip dates: condition, high and low temperature, rain chance, wind and "
        "a practical advisory. Dates beyond the forecast range show last year's weather on the same dates "
        "and say so."
    ),
)
def get_weather_forecast_tool(city: str, start_date: str, num_days: int) -> str:
    return _run(lambda: weather.find_weather(city, parse_date(start_date), num_days))


@tool(
    "estimate_trip_budget",
    args_schema=BudgetInput,
    description=(
        "Add up the whole trip: flights, hotel, food and local transport, and attraction tickets. Pass the "
        "traveller's budget to learn whether the plan fits and by how much. If it is over budget, pick a "
        "cheaper option and call this again."
    ),
)
def estimate_trip_budget_tool(
    outbound_flight_id: str,
    hotel_id: str,
    num_days: int,
    travellers: int,
    travel_style: str = "comfort",
    return_flight_id: Optional[str] = None,
    place_ids: Optional[list[str]] = None,
    budget_inr: Optional[int] = None,
) -> str:
    return _run(
        lambda: budget.estimate_budget_from_ids(
            outbound_flight_id,
            hotel_id,
            num_days,
            travellers,
            travel_style,
            return_flight_id,
            place_ids,
            budget_inr,
        )
    )


def get_langchain_tools() -> list[BaseTool]:
    """The full tool set handed to the agent."""
    return [
        list_supported_cities_tool,
        search_flights_tool,
        recommend_hotels_tool,
        discover_places_tool,
        group_places_by_day_tool,
        get_weather_forecast_tool,
        estimate_trip_budget_tool,
    ]

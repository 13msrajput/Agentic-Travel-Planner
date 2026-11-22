"""Flight search.

Direct flights come first. When a pair has no direct service on the chosen day
the search falls back to one-stop connections through a few big hubs, so any
two cities in the dataset can be linked.

Fares are per person, one way, economy.
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from ..data_loader import get_dataset, resolve_city
from ..exceptions import PlanningError
from ..schemas import Flight, FlightOption
from ..utils import MINUTES_PER_DAY, format_duration

SortBy = Literal["best_value", "cheapest", "fastest"]

# "Best value" trades fare against time: every hour in the air is priced at this
# many rupees, and awkward departure times or extra stops add a penalty.
VALUE_OF_TIME_PER_HOUR = 350
INCONVENIENT_HOUR_PENALTY = 600  # departures before 05:30 or after 22:30
STOP_PENALTY = 800

MIN_LAYOVER_MINUTES = 75
MAX_LAYOVER_MINUTES = 300
CONNECTION_HUBS = ("Delhi", "Mumbai", "Bengaluru", "Hyderabad")


# --------------------------------------------------------------------------
# Building options
# --------------------------------------------------------------------------


def _make_option(segments: list[Flight]) -> FlightOption:
    """Wrap one or more flight segments into a FlightOption with totals."""
    layover = 0
    duration = segments[0].duration_minutes
    for previous, following in zip(segments, segments[1:]):
        gap = (following.departure_minutes - previous.arrival_minutes) % MINUTES_PER_DAY
        layover += gap
        duration += gap + following.duration_minutes
    return FlightOption(
        option_id="+".join(s.flight_id for s in segments),
        segments=segments,
        price_per_person_inr=sum(s.price_inr for s in segments),
        total_duration_minutes=duration,
        layover_minutes=layover,
    )


def get_flight_option(option_id: str) -> FlightOption:
    """Rebuild a FlightOption from the id the search tool handed out."""
    flights_by_id = get_dataset().flights_by_id
    segments = []
    for flight_id in str(option_id).split("+"):
        flight = flights_by_id.get(flight_id.strip())
        if flight is None:
            raise PlanningError(f"Flight '{flight_id}' is not in the dataset.")
        segments.append(flight)
    return _make_option(segments)


def _direct_options(
    source: str, destination: str, travel_date: Optional[date]
) -> list[FlightOption]:
    flights = get_dataset().flights_by_route.get((source, destination), [])
    return [
        _make_option([f])
        for f in flights
        if travel_date is None or f.runs_on(travel_date)
    ]


def _connection_options(
    source: str, destination: str, travel_date: Optional[date]
) -> list[FlightOption]:
    """Same-day one-stop itineraries through the hubs, with a sensible layover."""
    dataset = get_dataset()
    options: list[FlightOption] = []
    for hub in CONNECTION_HUBS:
        if hub in (source, destination):
            continue
        first_legs = [
            f
            for f in dataset.flights_by_route.get((source, hub), [])
            if travel_date is None or f.runs_on(travel_date)
        ]
        second_legs = [
            f
            for f in dataset.flights_by_route.get((hub, destination), [])
            if travel_date is None or f.runs_on(travel_date)
        ]
        for first in first_legs:
            if first.arrives_next_day:
                continue
            for second in second_legs:
                gap = second.departure_minutes - first.arrival_minutes
                if MIN_LAYOVER_MINUTES <= gap <= MAX_LAYOVER_MINUTES:
                    options.append(_make_option([first, second]))
    return options


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------


def _inconvenience(option: FlightOption) -> int:
    penalty = STOP_PENALTY * option.stops
    departure = option.departure_minutes
    if departure < 5 * 60 + 30 or departure >= 22 * 60 + 30:
        penalty += INCONVENIENT_HOUR_PENALTY
    return penalty


def generalised_cost(option: FlightOption) -> float:
    """Fare plus the money-equivalent of travel time and inconvenience (lower is better)."""
    return (
        option.price_per_person_inr
        + VALUE_OF_TIME_PER_HOUR * option.total_duration_minutes / 60
        + _inconvenience(option)
    )


_SORT_KEYS = {
    "cheapest": lambda o: (o.price_per_person_inr, o.total_duration_minutes),
    "fastest": lambda o: (o.total_duration_minutes, o.price_per_person_inr),
    "best_value": lambda o: (generalised_cost(o), o.price_per_person_inr),
}


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def search_flight_options(
    source: str,
    destination: str,
    travel_date: Optional[date] = None,
    sort_by: SortBy = "best_value",
    max_price: Optional[int] = None,
    limit: int = 5,
    allow_connections: bool = True,
) -> list[FlightOption]:
    """Ranked flight options between two cities. Raises UnknownCityError or PlanningError."""
    origin, target = resolve_city(source).name, resolve_city(destination).name
    if origin == target:
        raise PlanningError("The origin and destination are the same city.")
    if sort_by not in _SORT_KEYS:
        raise PlanningError(f"sort_by must be one of {sorted(_SORT_KEYS)}.")

    options = _direct_options(origin, target, travel_date)
    if not options and allow_connections:
        options = _connection_options(origin, target, travel_date)
    if max_price:
        options = [o for o in options if o.price_per_person_inr <= max_price]
    options.sort(key=_SORT_KEYS[sort_by])
    return options[:limit]


def _describe(option: FlightOption, tags: list[str]) -> dict:
    return {
        "option_id": option.option_id,
        "airline": option.airline_label,
        "flight_numbers": option.flight_numbers,
        "departs": option.departure_time,
        "arrives": option.arrival_time
        + (" (+1 day)" if option.arrives_next_day else ""),
        "duration": format_duration(option.total_duration_minutes),
        "duration_minutes": option.total_duration_minutes,
        "stops": option.stops,
        "via": option.via,
        "price_per_person_inr": option.price_per_person_inr,
        "tags": tags,
    }


def find_flights(
    source: str,
    destination: str,
    travel_date: Optional[date] = None,
    sort_by: SortBy = "best_value",
    max_price_per_person: Optional[int] = None,
    limit: int = 5,
) -> dict:
    """Search result as a plain dict, shaped for the language model to read."""
    options = search_flight_options(
        source, destination, travel_date, sort_by, max_price_per_person, limit
    )
    origin, target = resolve_city(source).name, resolve_city(destination).name
    result = {
        "route": f"{origin} to {target}",
        "travel_date": travel_date.isoformat() if travel_date else None,
        "price_basis": "INR per person, one way, economy",
        "options": [],
    }
    if not options:
        result["note"] = (
            "No flights found for this route and date. Try another date, "
            "a higher price limit or a different city pair."
        )
        return result

    cheapest = min(options, key=_SORT_KEYS["cheapest"])
    fastest = min(options, key=_SORT_KEYS["fastest"])
    best = min(options, key=_SORT_KEYS["best_value"])
    for option in options:
        tags = [
            name
            for name, winner in (
                ("cheapest", cheapest),
                ("fastest", fastest),
                ("best_value", best),
            )
            if winner is option
        ]
        result["options"].append(_describe(option, tags))

    if options[0].stops:
        result["note"] = (
            f"No direct flights on this date, so these are one-stop connections "
            f"via {options[0].via}."
        )
    return result

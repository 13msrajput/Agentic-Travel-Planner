"""Turn a TripDraft (ids and prose) into a TripPlan (verified facts and numbers).

This is the checkpoint between "what the planner decided" and "what the user
sees". It re-reads every flight, hotel and attraction from the datasets by id,
attaches the weather, recomputes the budget, and records warnings about
anything that looks off. A language model can therefore choose, explain and
describe, but it cannot change a fare or invent a hotel.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Optional

from . import config
from .data_loader import resolve_city
from .exceptions import PlanningError
from .schemas import (
    DayPlan,
    DayWeather,
    FlightOption,
    PlannedActivity,
    TripDraft,
    TripPlan,
)
from .tools.budget import compute_budget
from .tools.flights import get_flight_option
from .tools.hotels import get_hotel
from .tools.places import get_place
from .tools.weather import get_weather
from .utils import format_inr, parse_date, short_date_range

logger = logging.getLogger(__name__)

MAX_REASONING_POINTS = 6
MAX_TIPS = 5
MAX_TEXT_LENGTH = 600


def _clean_lines(lines: list[str], limit: int) -> list[str]:
    """Trim, drop blanks and cap the length of model-written text."""
    cleaned = [
        str(line).strip()[:MAX_TEXT_LENGTH] for line in lines if str(line).strip()
    ]
    return cleaned[:limit]


def _check_flight(
    option: FlightOption,
    source: str,
    destination: str,
    day: dt.date,
    label: str,
    warnings: list[str],
) -> None:
    if option.source != source or option.destination != destination:
        raise PlanningError(
            f"The {label} flight {option.option_id} flies {option.source} to "
            f"{option.destination}, not {source} to {destination}."
        )
    if not option.segments[0].runs_on(day):
        warnings.append(
            f"The {label} flight {option.flight_numbers[0]} does not normally operate on "
            f"{day:%A}. Check the schedule before booking."
        )
    if option.stops:
        warnings.append(
            f"The {label} journey has a connection in {option.via} "
            f"({option.layover_minutes // 60}h {option.layover_minutes % 60:02d}m layover)."
        )


def assemble_plan(
    draft: TripDraft,
    *,
    engine: str,
    trace: Optional[list[str]] = None,
    warnings: Optional[list[str]] = None,
    weather_days: Optional[list[DayWeather]] = None,
) -> TripPlan:
    """Build the final plan. Raises PlanningError if the draft cannot be made consistent.

    weather_days can be passed in when the caller already fetched it (fast mode does, in parallel).
    """
    notes = list(warnings or [])

    try:
        start = parse_date(draft.start_date)
    except ValueError as exc:
        raise PlanningError(str(exc)) from exc
    num_days = draft.num_days
    if not config.MIN_TRIP_DAYS <= num_days <= config.MAX_TRIP_DAYS:
        raise PlanningError(
            f"A trip must be {config.MIN_TRIP_DAYS} to {config.MAX_TRIP_DAYS} days long, "
            f"but the plan has {num_days}."
        )
    end = start + dt.timedelta(days=num_days - 1)
    nights = num_days - 1
    travellers = max(draft.travellers, 1)
    rooms = -(-travellers // config.ROOM_OCCUPANCY)

    origin, destination = resolve_city(draft.origin), resolve_city(draft.destination)
    if origin.name == destination.name:
        raise PlanningError("The origin and destination are the same city.")

    # Flights and hotel are always re-read from the datasets by id.
    outbound = get_flight_option(draft.outbound_flight_id)
    _check_flight(outbound, origin.name, destination.name, start, "outbound", notes)
    return_flight = None
    if draft.return_flight_id:
        return_flight = get_flight_option(draft.return_flight_id)
        _check_flight(
            return_flight, destination.name, origin.name, end, "return", notes
        )
    hotel = get_hotel(draft.hotel_id)
    if hotel.city != destination.name:
        raise PlanningError(f"{hotel.name} is in {hotel.city}, not {destination.name}.")

    # Days: exactly num_days of them, each place used at most once and only if it is in the destination.
    by_day = {d.day: d for d in draft.days}
    used: set[str] = set()
    weather = {
        w.date: w
        for w in (weather_days or get_weather(destination.name, start, num_days))
    }
    days: list[DayPlan] = []
    for number in range(1, num_days + 1):
        day_draft = by_day.get(number)
        activities: list[PlannedActivity] = []
        for place_id in (day_draft.place_ids if day_draft else []):
            try:
                place = get_place(place_id)
            except PlanningError:
                notes.append(
                    f"Day {number}: the planner suggested an unknown place ({place_id}); it was left out."
                )
                continue
            if place.city != destination.name:
                notes.append(
                    f"Day {number}: {place.name} is not in {destination.name}; it was left out."
                )
                continue
            if place.place_id in used:
                continue
            used.add(place.place_id)
            activities.append(
                PlannedActivity(
                    place_id=place.place_id,
                    name=place.name,
                    category=place.category,
                    time_of_day=place.best_time,
                    duration_hours=place.avg_visit_hours,
                    entry_fee_inr=place.entry_fee_inr,
                    rating=place.rating,
                    description=place.description,
                    latitude=place.latitude,
                    longitude=place.longitude,
                )
            )
        day_date = start + dt.timedelta(days=number - 1)
        days.append(
            DayPlan(
                day_number=number,
                date=day_date,
                theme=(
                    day_draft.theme.strip()
                    if day_draft and day_draft.theme.strip()
                    else "Leisure and local exploring"
                ),
                activities=activities,
                weather=weather.get(day_date),
                note=(day_draft.note.strip()[:MAX_TEXT_LENGTH] if day_draft else ""),
            )
        )
    if len(by_day) > num_days:
        notes.append(
            "The planner returned more days than the trip length; the extra days were ignored."
        )

    sights = [get_place(a.place_id) for day in days for a in day.activities]
    budget = compute_budget(
        outbound=outbound,
        return_flight=return_flight,
        hotel=hotel,
        nights=nights,
        rooms=rooms,
        travellers=travellers,
        num_days=num_days,
        travel_style=draft.travel_style,
        places=sights,
        budget_limit=draft.budget_inr or None,
    )

    if budget.within_budget is False:
        notes.append(
            f"This plan costs about {format_inr(budget.total_inr)}, which is "
            f"{format_inr(-(budget.balance_inr or 0))} over your budget of "
            f"{format_inr(budget.budget_limit_inr)}. Consider a lower travel style, fewer paid "
            f"attractions or different dates."
        )
    if any(w.weather is None or w.weather.source == "unavailable" for w in days):
        notes.append(
            "Weather data could not be fetched for some days. Check a live forecast before you travel."
        )
    if any(w.weather and w.weather.source == "last_year_same_dates" for w in days):
        notes.append(
            "Some dates are too far ahead to forecast, so the weather shown is last year's on "
            "the same dates, a guide to the season rather than a forecast."
        )
    if not any(day.activities for day in days):
        notes.append(
            "No sightseeing could be scheduled with the time available on these flights."
        )

    summary = (
        draft.summary.strip()[:MAX_TEXT_LENGTH]
        or f"A {num_days}-day trip from {origin.name} to {destination.name}."
    )
    return TripPlan(
        title=f"{num_days}-day trip to {destination.name}",
        summary=summary,
        origin=origin.name,
        destination=destination.name,
        start_date=start,
        end_date=end,
        num_days=num_days,
        nights=nights,
        travellers=travellers,
        rooms=rooms,
        travel_style=draft.travel_style,
        outbound=outbound,
        return_flight=return_flight,
        hotel=hotel,
        days=days,
        budget=budget,
        reasoning=_clean_lines(draft.reasoning, MAX_REASONING_POINTS),
        tips=_clean_lines(draft.tips, MAX_TIPS),
        warnings=notes,
        engine=engine,
        agent_trace=list(trace or []),
    )


def describe_dates(plan: TripPlan) -> str:
    """'12-14 Feb 2027', for headings."""
    return short_date_range(plan.start_date, plan.end_date)

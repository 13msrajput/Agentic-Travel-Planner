"""Fast mode: run the tools in code, ask the model once.

The autonomous agent decides which tool to call at every step. That is flexible
but slow: each step is a round trip to the model, and each round trip resends
the tool descriptions and the whole conversation so far (roughly 17,000 tokens
for one trip). On a free tier with a tokens-per-minute limit, that means long
waits.

Fast mode keeps the model in charge of the decisions that need judgement, with
far less traffic:

1. In code (the searches take milliseconds): find flight options, shortlist
   hotels with a trip total for each, group the sights into days, and fetch the
   weather in the background.
2. One model call (about 2,000 tokens): choose a flight each way and a hotel from
   those lists, and write the summary, reasoning, tips and a theme and note for
   each day.
3. The same assembler as every other mode re-reads the choices from the
   datasets, so the model still cannot change a price or invent a place.

If the model picks something that was not on the lists, the assembler or this
module rejects the answer and the planner falls back to the rule-based plan.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Callable, Optional

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage

from . import config
from .agent import AgentRun, as_model, friendly_error
from .data_loader import get_dataset, resolve_city
from .exceptions import PlanningError
from .prompts import FAST_PROMPT
from .rule_based import (
    day_note,
    day_theme,
    first_day_hours,
    hotel_candidates,
    last_day_hours,
)
from .schemas import (
    DayDraft,
    DayWeather,
    FastChoice,
    FlightOption,
    Hotel,
    Place,
    TripDraft,
    TripRequest,
)
from .tools.budget import compute_budget
from .tools.flights import generalised_cost, search_flight_options
from .tools.places import group_places_by_day
from .tools.weather import get_weather
from .utils import format_duration

logger = logging.getLogger(__name__)

ProgressCallback = Optional[Callable[[str], None]]

MAX_THEME_LENGTH = 120
MAX_NOTE_LENGTH = 300


@dataclass
class Candidates:
    """Everything the model chooses from."""

    outbound: list[FlightOption]
    returns: list[FlightOption]
    hotels: list[
        tuple[Hotel, int, bool]
    ]  # hotel, estimated trip total, fits the budget
    groups: list[list[Place]]  # the day plan for the default (best-value) flights


# --------------------------------------------------------------------------
# Step 1: gather the candidates in code
# --------------------------------------------------------------------------


def _shortlist_hotels(
    request: TripRequest,
    outbound: FlightOption,
    return_flight: Optional[FlightOption],
    groups: list[list[Place]],
) -> list[tuple[Hotel, int, bool]]:
    """The best-fitting hotels, each with the trip total it would give. Hotels that fit the budget come first."""
    sights = [p for day in groups for p in day]
    scored = []
    for hotel in hotel_candidates(request.destination, request.travel_style):
        cost = compute_budget(
            outbound=outbound,
            return_flight=return_flight,
            hotel=hotel,
            nights=request.nights,
            rooms=request.rooms,
            travellers=request.travellers,
            num_days=request.num_days,
            travel_style=request.travel_style,
            places=sights,
            budget_limit=request.budget_inr,
        )
        scored.append(
            (
                hotel,
                cost.total_inr,
                request.budget_inr is None or bool(cost.within_budget),
            )
        )
    shortlist = [item for item in scored if item[2]][: config.FAST_HOTEL_CHOICES]
    if (
        len(shortlist) < config.FAST_HOTEL_CHOICES
    ):  # always leave the model something to choose from
        over_budget = sorted(
            (item for item in scored if not item[2]), key=lambda item: item[1]
        )
        shortlist += over_budget[: config.FAST_HOTEL_CHOICES - len(shortlist)]
    return shortlist


def gather_candidates(request: TripRequest) -> Candidates:
    """Run the flight, hotel and attraction searches. Raises PlanningError if there are no flights."""
    origin, destination = resolve_city(request.origin), resolve_city(
        request.destination
    )
    if origin.name == destination.name:
        raise PlanningError("The origin and destination are the same city.")
    request = request.model_copy(
        update={"origin": origin.name, "destination": destination.name}
    )

    outbound = search_flight_options(
        origin.name,
        destination.name,
        request.start_date,
        "best_value",
        limit=config.FAST_FLIGHT_CHOICES,
    )
    if not outbound:
        raise PlanningError(
            f"No flights were found from {origin.name} to {destination.name} "
            f"on {request.start_date:%d %b %Y}. Try a different date."
        )
    returns: list[FlightOption] = []
    if request.include_return_flight:
        returns = search_flight_options(
            destination.name,
            origin.name,
            request.end_date,
            "best_value",
            limit=config.FAST_FLIGHT_CHOICES,
        )
        if not returns:
            raise PlanningError(
                f"No return flights were found from {destination.name} to {origin.name} "
                f"on {request.end_date:%d %b %Y}."
            )

    default_return = returns[0] if returns else None
    groups = group_places_by_day(
        destination.name,
        request.num_days,
        request.interests,
        first_day_hours(outbound[0]),
        last_day_hours(default_return),
    )
    hotels = _shortlist_hotels(request, outbound[0], default_return, groups)
    return Candidates(outbound=outbound, returns=returns, hotels=hotels, groups=groups)


# --------------------------------------------------------------------------
# Step 2: one model call
# --------------------------------------------------------------------------


def _flight_lines(options: list[FlightOption]) -> list[str]:
    cheapest = min(
        options, key=lambda o: (o.price_per_person_inr, o.total_duration_minutes)
    )
    fastest = min(
        options, key=lambda o: (o.total_duration_minutes, o.price_per_person_inr)
    )
    best = min(options, key=generalised_cost)
    lines = []
    for option in options:
        tags = [
            name
            for name, winner in (
                ("best_value", best),
                ("cheapest", cheapest),
                ("fastest", fastest),
            )
            if winner is option
        ]
        stops = "nonstop" if option.stops == 0 else f"1 stop via {option.via}"
        lines.append(
            f"- id={option.option_id} | {option.airline_label} {' + '.join(option.flight_numbers)} | "
            f"{option.departure_time}-{option.arrival_time} | "
            f"{format_duration(option.total_duration_minutes)} | {stops} | "
            f"INR {option.price_per_person_inr} per person"
            + (f" | {', '.join(tags)}" if tags else "")
        )
    return lines


def _weather_lines(weather: Optional[list[DayWeather]]) -> list[str]:
    if not weather:
        return ["- weather data is not available, so keep the advice general"]
    lines = []
    for index, day in enumerate(weather, start=1):
        if day.source == "unavailable":
            lines.append(f"- Day {index} {day.date:%a %d %b}: unavailable")
            continue
        rain = (
            f", rain {day.rain_probability_pct}%"
            if day.rain_probability_pct is not None
            else ""
        )
        temps = (
            f", {day.temp_max_c:.0f}/{day.temp_min_c:.0f} C"
            if day.temp_max_c is not None
            else ""
        )
        lines.append(f"- Day {index} {day.date:%a %d %b}: {day.condition}{temps}{rain}")
    return lines


def build_prompt(
    request: TripRequest, candidates: Candidates, weather: Optional[list[DayWeather]]
) -> str:
    """The traveller's request plus every list the model may choose from, as compact text."""
    lines = [request.to_prompt(), "", "OUTBOUND FLIGHTS (economy, one way):"]
    lines += _flight_lines(candidates.outbound)
    if candidates.returns:
        lines += ["", "RETURN FLIGHTS:"] + _flight_lines(candidates.returns)
    else:
        lines += ["", "RETURN FLIGHTS: none needed, leave return_flight_id empty."]

    lines += [
        "",
        "HOTELS (per room per night; the trip total assumes the best_value flights):",
    ]
    for hotel, total, fits in candidates.hotels:
        fit = (
            (" | fits budget" if fits else " | over budget")
            if request.budget_inr
            else ""
        )
        lines.append(
            f"- id={hotel.hotel_id} | {hotel.name} | {hotel.area} | {hotel.stars}-star | "
            f"rating {hotel.rating} | INR {hotel.price_per_night_inr} per night | "
            f"trip total about INR {total}{fit}"
        )

    lines += ["", "WEATHER:"] + _weather_lines(weather)
    lines += ["", "SIGHTS PER DAY (already chosen, in visiting order):"]
    for index, places in enumerate(candidates.groups, start=1):
        shown = (
            "; ".join(f"{p.name} ({p.category}, {p.best_time})" for p in places)
            or "none (free day)"
        )
        lines.append(f"- Day {index}: {shown}")
    return "\n".join(lines)


def ask_model(prompt: str, llm) -> FastChoice:
    """One structured call. Raises PlanningError with a readable message if it fails."""
    chooser = create_agent(
        model=llm,
        tools=[],
        system_prompt=FAST_PROMPT,
        response_format=ToolStrategy(FastChoice),
    )
    try:
        result = chooser.invoke(
            {"messages": [HumanMessage(content=prompt)]}, config={"recursion_limit": 8}
        )
    except Exception as exc:  # noqa: BLE001 - provider errors of every kind end up here
        logger.warning("Fast planner model call failed: %s", exc, exc_info=True)
        raise PlanningError(friendly_error(exc)) from exc
    structured = result.get("structured_response")
    if structured is None:
        raise PlanningError("The model did not return a choice.")
    try:
        return as_model(structured, FastChoice)
    except ValueError as exc:
        raise PlanningError(f"The model's answer was malformed: {exc}") from exc


# --------------------------------------------------------------------------
# Step 3: turn the choice into a draft
# --------------------------------------------------------------------------


def _pick(
    options: list[FlightOption], chosen_id: Optional[str], label: str
) -> FlightOption:
    for option in options:
        if option.option_id == (chosen_id or "").strip():
            return option
    raise PlanningError(
        f"The model chose a {label} flight ({chosen_id}) that was not on the list."
    )


def build_draft(
    request: TripRequest, candidates: Candidates, choice: FastChoice
) -> TripDraft:
    """Check the model's choice against the lists and combine it with the day plan."""
    outbound = _pick(candidates.outbound, choice.outbound_flight_id, "outbound")
    return_flight = None
    if request.include_return_flight:
        return_flight = (
            _pick(candidates.returns, choice.return_flight_id, "return")
            if choice.return_flight_id
            else candidates.returns[0]
        )
    hotel = next(
        (h for h, _, _ in candidates.hotels if h.hotel_id == choice.hotel_id.strip()),
        None,
    )
    if hotel is None:
        raise PlanningError(
            f"The model chose a hotel ({choice.hotel_id}) that was not on the list."
        )

    # The day plan was built for the default flights. If the model chose others, the time on the first
    # and last day may differ, so the plan is rebuilt and the model's wording is kept only for days
    # whose sights did not change.
    groups = candidates.groups
    if outbound is not candidates.outbound[0] or (
        return_flight and return_flight is not candidates.returns[0]
    ):
        groups = group_places_by_day(
            request.destination,
            request.num_days,
            request.interests,
            first_day_hours(outbound),
            last_day_hours(return_flight),
        )
    destination = resolve_city(request.destination)
    wording = {d.day: d for d in choice.days}
    days = []
    for index, places in enumerate(groups, start=1):
        unchanged = [p.place_id for p in places] == [
            p.place_id for p in candidates.groups[index - 1]
        ]
        said = wording.get(index) if unchanged else None
        theme = (said.theme.strip()[:MAX_THEME_LENGTH] if said else "") or day_theme(
            places, destination
        )
        note = (said.note.strip()[:MAX_NOTE_LENGTH] if said else "") or day_note(
            index, request.num_days, places, outbound, return_flight
        )
        days.append(
            DayDraft(
                day=index,
                theme=theme,
                place_ids=[p.place_id for p in places],
                note=note,
            )
        )

    return TripDraft(
        origin=request.origin,
        destination=request.destination,
        start_date=request.start_date.isoformat(),
        num_days=request.num_days,
        travellers=request.travellers,
        travel_style=request.travel_style,
        budget_inr=request.budget_inr,
        outbound_flight_id=outbound.option_id,
        return_flight_id=return_flight.option_id if return_flight else None,
        hotel_id=hotel.hotel_id,
        days=days,
        summary=choice.summary,
        reasoning=choice.reasoning,
        tips=choice.tips,
    )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def run_fast_planner(
    request: TripRequest, llm, progress: ProgressCallback = None
) -> AgentRun:
    """Plan a trip with a single model call. Raises PlanningError if anything goes wrong."""

    def say(message: str, trace: Optional[list[str]] = None) -> None:
        if trace is not None:
            trace.append(message)
        if progress:
            progress(message)

    trace: list[str] = []
    get_dataset()  # load the data before any thread needs it
    request = request.model_copy(
        update={
            "origin": resolve_city(request.origin).name,
            "destination": resolve_city(request.destination).name,
        }
    )
    started = time.perf_counter()

    # The weather is the only network call besides the model, so fetch it while the searches run.
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        weather_future = pool.submit(
            get_weather, request.destination, request.start_date, request.num_days
        )

        say("Searching flights, hotels and attractions")
        candidates = gather_candidates(request)
        trace.append(
            f"Searched flights, hotels and attractions in code "
            f"({time.perf_counter() - started:.1f} s)"
        )

        try:
            weather = weather_future.result(timeout=config.WEATHER_WAIT_SECONDS)
        except FutureTimeout:
            weather = (
                None  # do not keep the model waiting; the plan still gets it below
            )
        say("Asking the model to choose and write the plan")
        asked = time.perf_counter()
        choice = ask_model(build_prompt(request, candidates, weather), llm)
        say(
            f"The model chose the flights and hotel and wrote the plan ({time.perf_counter() - asked:.1f} s)",
            trace,
        )

        draft = build_draft(request, candidates, choice)
        weather = weather or weather_future.result()
    finally:
        pool.shutdown(wait=False)  # never block an error on a slow weather request

    say("Checked the weather and worked out the budget", trace)
    return AgentRun(draft=draft, trace=trace, weather=weather)

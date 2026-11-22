"""Insights and quality checks for a finished TripPlan.

Everything here is computed from the plan and the datasets, independently of
which engine produced the plan. The checks are therefore an honest second
opinion: they re-derive prices, re-check the schedule and re-measure the days
instead of trusting what the planner said.

    verify_plan(plan)      a checklist (pass / note / fail) for the plan
    day_metrics(plan)      stops, hours and route length for each day
    trip_insights(plan)    headline numbers for the whole trip
    alternatives(plan)     other flights and hotels, with their effect on the total
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import config
from .data_loader import get_dataset, resolve_city
from .rule_based import band_distance, first_day_hours, hotel_candidates, last_day_hours
from .schemas import FlightOption, TripPlan
from .tools.budget import compute_budget
from .tools.flights import search_flight_options
from .tools.places import (
    cluster_hours,
    day_capacities,
    distance_from_centre_km,
    get_place,
)
from .utils import format_inr, haversine_km

EXCURSION_KM = 25.0  # a sight this far from the centre makes the day an excursion
COMPACT_DAY_KM = 25.0  # average route length per day that still counts as compact
TOP_RATED_COUNT = 5  # "top-rated sights" means the best five in the city
TIME_TOLERANCE_HOURS = 0.05

Status = Literal["pass", "note", "fail"]


@dataclass(frozen=True)
class DayMetrics:
    day_number: int
    stops: int
    visit_hours: float  # time spent at the sights themselves
    hours_used: float  # visiting, hopping between sights and any excursion travel
    hours_available: float  # what the flights leave for sightseeing that day
    travel_km: float  # straight-line distance along the day's route
    excursion: bool


@dataclass(frozen=True)
class Check:
    title: str
    status: Status
    detail: str


@dataclass(frozen=True)
class Insights:
    sights: int
    free_sights: int
    avg_travel_km: float
    top_rated_included: int
    top_rated_total: int
    per_person_per_day_inr: int


@dataclass(frozen=True)
class Alternative:
    label: str
    detail: str
    delta_inr: int  # change in the trip total for the whole group (+ dearer, - cheaper)
    ref: str  # hotel_id or flight option_id, so a choice can be applied to the plan


@dataclass(frozen=True)
class Alternatives:
    hotels: list[Alternative]
    outbound: list[Alternative]
    returns: list[Alternative]


# --------------------------------------------------------------------------
# Route metrics
# --------------------------------------------------------------------------


def day_metrics(plan: TripPlan) -> list[DayMetrics]:
    """Measure each day of the plan: how many stops, how much time, how far."""
    city = resolve_city(plan.destination)
    capacities = day_capacities(
        plan.num_days,
        first_day_hours(plan.outbound),
        last_day_hours(plan.return_flight),
        config.SIGHTSEEING_HOURS_PER_DAY,
    )
    metrics = []
    for day, available in zip(plan.days, capacities):
        places = [get_place(a.place_id) for a in day.activities]
        km = sum(
            haversine_km(a.latitude, a.longitude, b.latitude, b.longitude)
            for a, b in zip(places, places[1:])
        )
        metrics.append(
            DayMetrics(
                day_number=day.day_number,
                stops=len(places),
                visit_hours=round(sum(p.avg_visit_hours for p in places), 1),
                hours_used=round(cluster_hours(places, city), 1),
                hours_available=available,
                travel_km=round(km, 1),
                excursion=any(
                    distance_from_centre_km(p, city) > EXCURSION_KM for p in places
                ),
            )
        )
    return metrics


# --------------------------------------------------------------------------
# Quality checks
# --------------------------------------------------------------------------


def _check_flights(plan: TripPlan) -> Check:
    problems = []
    legs = [("outbound", plan.outbound, plan.origin, plan.destination, plan.start_date)]
    if plan.return_flight:
        legs.append(
            ("return", plan.return_flight, plan.destination, plan.origin, plan.end_date)
        )
    for label, option, source, target, day in legs:
        if option.source != source or option.destination != target:
            problems.append(f"the {label} flight does not fly {source} to {target}")
        elif not option.segments[0].runs_on(day):
            problems.append(
                f"{option.flight_numbers[0]} does not usually operate on {day:%A}"
            )
    if problems:
        return Check(
            "Flights match the route and the travel days",
            "fail",
            "; ".join(problems).capitalize() + ".",
        )
    detail = f"{len(legs)} flight{'s' if len(legs) > 1 else ''} checked against the schedule."
    return Check("Flights match the route and the travel days", "pass", detail)


def _check_prices(plan: TripPlan) -> Check:
    dataset = get_dataset()
    mismatches = []
    options = [plan.outbound] + ([plan.return_flight] if plan.return_flight else [])
    for option in options:
        for segment in option.segments:
            record = dataset.flights_by_id.get(segment.flight_id)
            if record is None or record.price_inr != segment.price_inr:
                mismatches.append(segment.flight_id)
    hotel = dataset.hotels_by_id.get(plan.hotel.hotel_id)
    if hotel is None or hotel.price_per_night_inr != plan.hotel.price_per_night_inr:
        mismatches.append(plan.hotel.hotel_id)
    if mismatches:
        return Check(
            "Prices come from the datasets",
            "fail",
            f"Mismatch for {', '.join(mismatches)}.",
        )
    return Check(
        "Prices come from the datasets",
        "pass",
        "Every fare and hotel rate matches its dataset record.",
    )


def _check_budget_arithmetic(plan: TripPlan) -> Check:
    sights = [get_place(a.place_id) for day in plan.days for a in day.activities]
    recomputed = compute_budget(
        outbound=plan.outbound,
        return_flight=plan.return_flight,
        hotel=plan.hotel,
        nights=plan.nights,
        rooms=plan.rooms,
        travellers=plan.travellers,
        num_days=plan.num_days,
        travel_style=plan.travel_style,
        places=sights,
        budget_limit=plan.budget.budget_limit_inr,
    )
    if recomputed.total_inr != plan.budget.total_inr:
        return Check(
            "Budget adds up",
            "fail",
            f"Recomputed {format_inr(recomputed.total_inr)} but the plan says "
            f"{format_inr(plan.budget.total_inr)}.",
        )
    return Check(
        "Budget adds up",
        "pass",
        f"The total of {format_inr(plan.budget.total_inr)} was recomputed from the datasets and matches.",
    )


def _check_time(plan: TripPlan, metrics: list[DayMetrics]) -> Check:
    over = [
        m for m in metrics if m.hours_used > m.hours_available + TIME_TOLERANCE_HOURS
    ]
    if not over:
        return Check(
            "Every day fits the time available",
            "pass",
            "Sightseeing, hops and travel stay within the hours the flights leave free.",
        )
    worst = ", ".join(
        f"day {m.day_number} needs {m.hours_used:g} h of {m.hours_available:g} h"
        for m in over
    )
    return Check("Every day fits the time available", "note", f"Tight: {worst}.")


def _check_duplicates(plan: TripPlan) -> Check:
    ids = [a.place_id for day in plan.days for a in day.activities]
    if len(ids) != len(set(ids)):
        return Check(
            "No sight is repeated", "fail", "At least one sight appears on two days."
        )
    return Check(
        "No sight is repeated", "pass", f"{len(ids)} sights, each planned once."
    )


def _check_compact(metrics: list[DayMetrics]) -> Check:
    normal = [m for m in metrics if m.stops > 1 and not m.excursion]
    if not normal:
        return Check(
            "Days are geographically compact",
            "pass",
            "No multi-stop city days to measure.",
        )
    average = sum(m.travel_km for m in normal) / len(normal)
    if average <= COMPACT_DAY_KM:
        return Check(
            "Days are geographically compact",
            "pass",
            f"Sights on a day are about {average:.0f} km apart on average.",
        )
    return Check(
        "Days are geographically compact",
        "note",
        f"Sights on a day are about {average:.0f} km apart on average, which is on the long side.",
    )


def _check_weather(plan: TripPlan) -> Check:
    sources = [d.weather.source if d.weather else "unavailable" for d in plan.days]
    live = sources.count("forecast")
    past = sources.count("last_year_same_dates")
    missing = sources.count("unavailable")
    if missing:
        return Check(
            "Weather is covered",
            "note",
            f"{missing} of {len(sources)} days have no weather data.",
        )
    if past:
        return Check(
            "Weather is covered",
            "note",
            f"{live} days use the live forecast and {past} use last year's weather on the same dates.",
        )
    return Check(
        "Weather is covered",
        "pass",
        f"All {live} days use the live Open-Meteo forecast.",
    )


def _check_budget_limit(plan: TripPlan) -> Check | None:
    budget = plan.budget
    if not budget.budget_limit_inr:
        return None
    if budget.within_budget:
        return Check(
            "Within your budget",
            "pass",
            f"{format_inr(budget.balance_inr)} under the limit of {format_inr(budget.budget_limit_inr)}.",
        )
    return Check(
        "Within your budget",
        "fail",
        f"{format_inr(-(budget.balance_inr or 0))} over the limit of {format_inr(budget.budget_limit_inr)}.",
    )


def _check_style(plan: TripPlan) -> Check:
    if band_distance(plan.hotel, plan.travel_style) == 0:
        return Check(
            "Hotel suits the travel style",
            "pass",
            f"{plan.hotel.stars}-star fits the {plan.travel_style} style.",
        )
    return Check(
        "Hotel suits the travel style",
        "note",
        f"{plan.hotel.stars}-star is outside the usual {plan.travel_style} range, chosen to fit the budget.",
    )


def verify_plan(plan: TripPlan) -> list[Check]:
    """A checklist for the plan. Re-derives facts from the datasets instead of trusting the planner."""
    metrics = day_metrics(plan)
    checks = [
        _check_flights(plan),
        _check_prices(plan),
        _check_budget_arithmetic(plan),
        _check_time(plan, metrics),
        _check_duplicates(plan),
        _check_compact(metrics),
        _check_weather(plan),
        _check_style(plan),
    ]
    limit = _check_budget_limit(plan)
    if limit:
        checks.append(limit)
    return checks


def summarise_checks(checks: list[Check]) -> tuple[int, int, int]:
    """(passed, to review, failed)."""
    return (
        sum(c.status == "pass" for c in checks),
        sum(c.status == "note" for c in checks),
        sum(c.status == "fail" for c in checks),
    )


# --------------------------------------------------------------------------
# Headline numbers
# --------------------------------------------------------------------------


def trip_insights(plan: TripPlan) -> Insights:
    metrics = day_metrics(plan)
    activities = [a for day in plan.days for a in day.activities]
    normal = [m for m in metrics if m.stops > 1 and not m.excursion]
    average = sum(m.travel_km for m in normal) / len(normal) if normal else 0.0

    city_places = get_dataset().places_by_city.get(plan.destination, [])
    top = sorted(city_places, key=lambda p: (-p.rating, p.name))[:TOP_RATED_COUNT]
    planned_ids = {a.place_id for a in activities}
    return Insights(
        sights=len(activities),
        free_sights=sum(a.entry_fee_inr == 0 for a in activities),
        avg_travel_km=round(average, 1),
        top_rated_included=sum(p.place_id in planned_ids for p in top),
        top_rated_total=len(top),
        per_person_per_day_inr=round(
            plan.budget.total_inr / max(plan.travellers, 1) / max(plan.num_days, 1)
        ),
    )


# --------------------------------------------------------------------------
# Alternatives
# --------------------------------------------------------------------------


def _flight_alternative(
    option: FlightOption, chosen: FlightOption, travellers: int
) -> Alternative:
    stops = "non-stop" if option.stops == 0 else f"1 stop via {option.via}"
    arrival = option.arrival_time + (" +1" if option.arrives_next_day else "")
    return Alternative(
        label=f"{option.airline_label} {' + '.join(option.flight_numbers)}",
        detail=f"{option.departure_time} to {arrival}, {stops}, {format_inr(option.price_per_person_inr)} per person",
        delta_inr=(option.price_per_person_inr - chosen.price_per_person_inr)
        * travellers,
        ref=option.option_id,
    )


def alternatives(plan: TripPlan, limit: int = 3) -> Alternatives:
    """Other hotels and flights worth considering, with the effect of each on the trip total."""
    rooms_nights = plan.nights * plan.rooms
    hotels = [
        Alternative(
            label=f"{h.name}",
            detail=f"{h.area}, {h.stars}-star, rated {h.rating}, {format_inr(h.price_per_night_inr)} per night",
            delta_inr=(h.price_per_night_inr - plan.hotel.price_per_night_inr)
            * rooms_nights,
            ref=h.hotel_id,
        )
        for h in hotel_candidates(plan.destination, plan.travel_style)
        if h.hotel_id != plan.hotel.hotel_id
    ][:limit]

    def other_flights(
        source: str, target: str, day, chosen: FlightOption
    ) -> list[Alternative]:
        options = search_flight_options(
            source, target, day, "best_value", limit=limit + 1
        )
        return [
            _flight_alternative(o, chosen, plan.travellers)
            for o in options
            if o.option_id != chosen.option_id
        ][:limit]

    outbound = other_flights(
        plan.origin, plan.destination, plan.start_date, plan.outbound
    )
    returns = (
        other_flights(plan.destination, plan.origin, plan.end_date, plan.return_flight)
        if plan.return_flight
        else []
    )
    return Alternatives(hotels=hotels, outbound=outbound, returns=returns)

"""Rule-based planner.

It drives the same tools as the AI agent, but with fixed rules instead of a
language model deciding what to do. It exists for three reasons:

* it works with no API key, so the app is usable out of the box;
* it is the safety net when the AI agent fails (rate limit, bad key, outage);
* it lets the whole pipeline be tested end to end without any network calls.

The output is a TripDraft, exactly like the agent's, so both paths share the
same assembler afterwards.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

from . import config
from .data_loader import get_dataset, resolve_city
from .exceptions import PlanningError
from .schemas import DayDraft, FlightOption, Hotel, Place, TripDraft, TripRequest
from .tools.budget import compute_budget
from .tools.flights import search_flight_options
from .tools.hotels import search_hotels
from .tools.places import distance_from_centre_km, group_places_by_day
from .utils import format_duration, format_inr

# Guest-rating floor for each style, relaxed automatically if nothing qualifies.
STYLE_MIN_RATING = {"budget": 3.8, "comfort": 4.2, "luxury": 4.4}
# Luxury travellers are ranked by rating; everyone else by value for money.
STYLE_HOTEL_SORT = {"budget": "best_value", "comfort": "best_value", "luxury": "rating"}

HOURS_AFTER_ARRIVAL_BEFORE_SIGHTS = 2.0  # airport transfer and hotel check-in
LAST_SIGHTSEEING_HOUR = 21.0  # day-one sightseeing winds down around nine
HOURS_BEFORE_DEPARTURE_AT_AIRPORT = 3.0  # transfer plus check-in and security
DAY_START_HOUR = 9.0

CATEGORY_LABELS = {
    "heritage": "Heritage and history",
    "spiritual": "Temples and spiritual sites",
    "nature": "Parks and nature",
    "beach": "Beaches and coast",
    "adventure": "Adventure and activities",
    "culture": "Museums and culture",
    "food": "Food trail",
    "shopping": "Markets and shopping",
    "nightlife": "An evening out",
    "scenic": "Viewpoints and scenery",
    "wildlife": "Wildlife",
}


# --------------------------------------------------------------------------
# Time available on the first and last day
# --------------------------------------------------------------------------


def first_day_hours(outbound: FlightOption) -> float:
    """Sightseeing hours left on the arrival day, given when the flight lands."""
    arrival_hour = outbound.arrival_minutes / 60
    if outbound.arrives_next_day:
        return 0.0
    free = LAST_SIGHTSEEING_HOUR - (arrival_hour + HOURS_AFTER_ARRIVAL_BEFORE_SIGHTS)
    return round(min(max(free, 0.0), config.SIGHTSEEING_HOURS_PER_DAY), 1)


def last_day_hours(return_flight: Optional[FlightOption]) -> float:
    """Sightseeing hours before heading to the airport on the last day."""
    if return_flight is None:
        return config.SIGHTSEEING_HOURS_PER_DAY
    departure_hour = return_flight.departure_minutes / 60
    free = departure_hour - HOURS_BEFORE_DEPARTURE_AT_AIRPORT - DAY_START_HOUR
    return round(min(max(free, 0.0), config.SIGHTSEEING_HOURS_PER_DAY), 1)


# --------------------------------------------------------------------------
# Choosing hotels
# --------------------------------------------------------------------------


def band_distance(hotel: Hotel, style: str) -> int:
    """0 if the hotel sits inside the style's star band, otherwise how many stars outside it."""
    low, high = config.STYLE_STAR_BANDS[style]
    if hotel.stars < low:
        return low - hotel.stars
    return max(hotel.stars - high, 0)


def hotel_candidates(city: str, style: str) -> list[Hotel]:
    """Every hotel in the city, ordered from the best fit for the style to the weakest.

    Hotels inside the style's star band come first (those above the guest-rating floor ahead of the
    rest), then hotels one star outside it, and so on. If the budget rules out the best fits, the
    planner therefore steps down one band at a time instead of jumping to the cheapest bed.
    """
    floor = STYLE_MIN_RATING[style]
    hotels = search_hotels(city, sort_by=STYLE_HOTEL_SORT[style], limit=500)
    # sorted() is stable, so within a tie the value (or rating) order is preserved.
    return sorted(hotels, key=lambda h: (band_distance(h, style), h.rating < floor))


# --------------------------------------------------------------------------
# Wording helpers
# --------------------------------------------------------------------------


def day_theme(places: list[Place], city) -> str:
    if not places:
        return "Leisure and local exploring"
    far = [p for p in places if distance_from_centre_km(p, city) > 25]
    if far and len(places) <= 2:
        return f"Day trip: {far[0].name}"
    counts = Counter(p.category for p in places)
    top = [category for category, _ in counts.most_common(2)]
    if len(top) == 1:
        return CATEGORY_LABELS[top[0]]
    return f"{CATEGORY_LABELS[top[0]]}, with {CATEGORY_LABELS[top[1]].lower()}"


def day_note(
    index: int,
    total: int,
    places: list[Place],
    outbound: FlightOption,
    return_flight: Optional[FlightOption],
) -> str:
    if index == 1 and total > 1:
        return (
            f"Arrive on {outbound.airline_label} {' + '.join(outbound.flight_numbers)} at "
            f"{outbound.arrival_time}; settle in before heading out."
        )
    if index == total and return_flight is not None:
        return (
            f"Check out and leave for the airport in good time for the "
            f"{return_flight.departure_time} departure."
        )
    if not places:
        return "No fixed plans today: rest, shop or revisit a favourite spot."
    return ""


# --------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------


def _first_fit(
    request: TripRequest,
    destination,
    flight_pairs,
    hotels: list[Hotel],
    exclude_ids: set[str],
):
    """The first (flights, hotel, day plan, cost) combination that fits the budget, or None.

    Flight pairs are tried in order, and for each one the hotels from best to weakest fit.
    """
    for outbound, return_flight in flight_pairs:
        try:
            groups = group_places_by_day(
                destination.name,
                request.num_days,
                request.interests,
                first_day_hours(outbound),
                last_day_hours(return_flight),
                exclude_ids=exclude_ids,
            )
        except PlanningError:
            return None  # nothing left to visit once these places are excluded
        sights = [p for day in groups for p in day]
        for hotel in hotels:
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
            if request.budget_inr is None or cost.within_budget:
                return outbound, return_flight, hotel, groups, cost
    return None


def build_draft(request: TripRequest) -> TripDraft:
    """Pick flights, a hotel and a day-by-day plan using fixed rules."""
    origin, destination = resolve_city(request.origin), resolve_city(
        request.destination
    )
    if origin.name == destination.name:
        raise PlanningError("The origin and destination are the same city.")

    outbound_options = search_flight_options(
        origin.name, destination.name, request.start_date, "best_value", limit=8
    )
    if not outbound_options:
        raise PlanningError(
            f"No flights were found from {origin.name} to {destination.name} "
            f"on {request.start_date:%d %b %Y}. Try a different date."
        )
    return_options: list[FlightOption] = []
    if request.include_return_flight:
        return_options = search_flight_options(
            destination.name, origin.name, request.end_date, "best_value", limit=8
        )
        if not return_options:
            raise PlanningError(
                f"No return flights were found from {destination.name} to "
                f"{origin.name} on {request.end_date:%d %b %Y}."
            )

    hotels = hotel_candidates(destination.name, request.travel_style)

    def cheapest(options: list[FlightOption]) -> Optional[FlightOption]:
        return (
            min(
                options,
                key=lambda o: (o.price_per_person_inr, o.total_duration_minutes),
            )
            if options
            else None
        )

    # Try best-value flights first. If nothing fits the budget, fall back to the cheapest ones.
    flight_pairs = [
        (outbound_options[0], return_options[0] if return_options else None),
        (cheapest(outbound_options), cheapest(return_options)),
    ]
    # First choice: keep every planned sight. If even the cheapest hotel is too dear, try again
    # without the paid attractions. If nothing fits, show the cheapest plan so the user can
    # see how close it gets.
    chosen = _first_fit(request, destination, flight_pairs, hotels, set())
    dropped_paid = False
    if chosen is None and request.budget_inr:
        paid = {
            p.place_id
            for p in get_dataset().places_by_city.get(destination.name, [])
            if p.entry_fee_inr > 0
        }
        chosen = _first_fit(request, destination, flight_pairs, hotels, paid)
        dropped_paid = chosen is not None

    if chosen is None:
        outbound, return_flight = flight_pairs[1]
        groups = group_places_by_day(
            destination.name,
            request.num_days,
            request.interests,
            first_day_hours(outbound),
            last_day_hours(return_flight),
        )
        hotel = min(hotels, key=lambda h: h.price_per_night_inr)
        sights = [p for day in groups for p in day]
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
        chosen = (outbound, return_flight, hotel, groups, cost)

    outbound, return_flight, hotel, groups, cost = chosen

    days = [
        DayDraft(
            day=i,
            theme=day_theme(places, destination),
            place_ids=[p.place_id for p in places],
            note=day_note(i, request.num_days, places, outbound, return_flight),
        )
        for i, places in enumerate(groups, start=1)
    ]

    interests = (
        ", ".join(request.interests) if request.interests else "the best-rated sights"
    )
    hotel_line = (
        f"Hotel: {hotel.name} ({hotel.stars}-star, guest rating {hotel.rating}) at "
        f"{format_inr(hotel.price_per_night_inr)} per night"
    )
    if band_distance(hotel, request.travel_style) == 0:
        hotel_reason = f"{hotel_line} is the best-value {request.travel_style}-range option that fits."
    else:
        hotel_reason = (
            f"{hotel_line} was the best choice within your budget; hotels in the "
            f"{request.travel_style} range were over it."
        )
    summary = (
        f"A {request.num_days}-day {request.travel_style} trip from {origin.name} to "
        f"{destination.name} for {request.travellers} "
        f"traveller{'s' if request.travellers > 1 else ''}, built around {interests}. "
        f"The plan keeps each day geographically compact and fits the flight timings."
    )
    reasoning = [
        (
            f"Flight: {outbound.airline_label} {' + '.join(outbound.flight_numbers)} at "
            f"{format_inr(outbound.price_per_person_inr)} per person, {format_duration(outbound.total_duration_minutes)}, "
            f"was the best balance of fare and travel time among {len(outbound_options)} options."
        ),
        hotel_reason,
        (
            "Itinerary: sights were grouped by location and ordered morning to evening; the arrival "
            "and departure days are shorter to match the flight times."
        ),
    ]
    if request.budget_inr:
        verdict = "fits within" if cost.within_budget else "exceeds"
        reasoning.append(
            f"Budget: the estimated total of {format_inr(cost.total_inr)} {verdict} "
            f"your budget of {format_inr(request.budget_inr)}."
        )
    if dropped_paid:
        reasoning.append(
            "Paid attractions were left out and free sights chosen instead, because "
            "the budget did not allow for entry tickets on top of the flights and stay."
        )
    tips = [
        f"Best time to visit {destination.name}: {destination.best_season}.",
        "Entry fees shown are for Indian adults; foreign visitors pay more at many monuments.",
        "Book popular tickets and guided visits ahead, especially at weekends.",
    ]

    return TripDraft(
        origin=origin.name,
        destination=destination.name,
        start_date=request.start_date.isoformat(),
        num_days=request.num_days,
        travellers=request.travellers,
        travel_style=request.travel_style,
        budget_inr=request.budget_inr,
        outbound_flight_id=outbound.option_id,
        return_flight_id=return_flight.option_id if return_flight else None,
        hotel_id=hotel.hotel_id,
        days=days,
        summary=summary,
        reasoning=reasoning,
        tips=tips,
    )

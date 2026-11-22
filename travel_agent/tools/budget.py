"""Trip budget: flights + hotel + food and local transport + attraction tickets.

compute_budget() is a plain function used by the planner, the assembler and the
agent's tool. Keeping the arithmetic in one place guarantees the number the
agent sees while it plans is the same number the user sees at the end.
"""

from __future__ import annotations

from typing import Iterable, Optional

from .. import config
from ..exceptions import PlanningError
from ..schemas import BudgetBreakdown, BudgetLine, FlightOption, Hotel, Place
from ..utils import format_inr
from .flights import get_flight_option
from .hotels import get_hotel
from .places import get_place


def compute_budget(
    *,
    outbound: Optional[FlightOption],
    return_flight: Optional[FlightOption],
    hotel: Hotel,
    nights: int,
    rooms: int,
    travellers: int,
    num_days: int,
    travel_style: str,
    places: Iterable[Place],
    budget_limit: Optional[int] = None,
) -> BudgetBreakdown:
    """Add everything up. All amounts are whole rupees for the whole group."""
    places = list(places)

    flight_legs = [leg for leg in (outbound, return_flight) if leg is not None]
    flights_total = sum(leg.price_per_person_inr for leg in flight_legs) * travellers
    hotel_total = hotel.price_per_night_inr * nights * rooms
    daily_rate = config.DAILY_LOCAL_SPEND.get(
        travel_style, config.DAILY_LOCAL_SPEND["comfort"]
    )
    local_total = daily_rate * travellers * num_days
    tickets_total = sum(p.entry_fee_inr for p in places) * travellers

    total = flights_total + hotel_total + local_total + tickets_total
    plural = "s" if travellers > 1 else ""
    legs = (
        " + ".join(format_inr(leg.price_per_person_inr) for leg in flight_legs)
        or "none"
    )
    lines = [
        BudgetLine(
            label="Flights",
            detail=f"{travellers} traveller{plural} x ({legs}) per person",
            amount_inr=flights_total,
        ),
        BudgetLine(
            label="Hotel",
            detail=f"{nights} night{'s' if nights != 1 else ''} x {rooms} room{'s' if rooms != 1 else ''} "
            f"x {format_inr(hotel.price_per_night_inr)}",
            amount_inr=hotel_total,
        ),
        BudgetLine(
            label="Food and local transport",
            detail=(
                f"{num_days} days x {travellers} traveller{plural} x "
                f"{format_inr(daily_rate)} ({travel_style} style)"
            ),
            amount_inr=local_total,
        ),
        BudgetLine(
            label="Attraction tickets",
            detail=f"{len(places)} sights, entry fees for {travellers} traveller{plural}",
            amount_inr=tickets_total,
        ),
    ]
    within = None if not budget_limit else total <= budget_limit
    balance = None if not budget_limit else budget_limit - total
    return BudgetBreakdown(
        flights_inr=flights_total,
        hotel_inr=hotel_total,
        food_and_local_inr=local_total,
        attractions_inr=tickets_total,
        total_inr=total,
        per_person_inr=int(round(total / max(travellers, 1))),
        budget_limit_inr=budget_limit,
        within_budget=within,
        balance_inr=balance,
        lines=lines,
    )


def estimate_budget_from_ids(
    outbound_flight_id: str,
    hotel_id: str,
    num_days: int,
    travellers: int,
    travel_style: str = "comfort",
    return_flight_id: Optional[str] = None,
    place_ids: Optional[list[str]] = None,
    budget_inr: Optional[int] = None,
) -> dict:
    """The agent-facing version: takes ids, returns a plain dict."""
    if num_days < 2:
        raise PlanningError("A trip needs at least 2 days to include a hotel night.")
    if travel_style not in config.TRAVEL_STYLES:
        raise PlanningError(
            f"travel_style must be one of {list(config.TRAVEL_STYLES)}."
        )
    nights = num_days - 1
    rooms = -(-travellers // config.ROOM_OCCUPANCY)  # ceiling division
    outbound = get_flight_option(outbound_flight_id)
    return_flight = get_flight_option(return_flight_id) if return_flight_id else None
    hotel = get_hotel(hotel_id)
    places = [get_place(pid) for pid in (place_ids or [])]

    breakdown = compute_budget(
        outbound=outbound,
        return_flight=return_flight,
        hotel=hotel,
        nights=nights,
        rooms=rooms,
        travellers=travellers,
        num_days=num_days,
        travel_style=travel_style,
        places=places,
        budget_limit=budget_inr,
    )
    result = {
        "currency": "INR",
        "travellers": travellers,
        "rooms": rooms,
        "line_items": [
            {"item": line.label, "detail": line.detail, "amount_inr": line.amount_inr}
            for line in breakdown.lines
        ],
        "total_inr": breakdown.total_inr,
        "per_person_inr": breakdown.per_person_inr,
    }
    if budget_inr:
        result["budget_inr"] = budget_inr
        result["within_budget"] = breakdown.within_budget
        result["balance_inr"] = breakdown.balance_inr
        if not breakdown.within_budget:
            result["advice"] = (
                "Over budget. Choose a cheaper hotel or flight, or drop paid "
                "attractions, then estimate again."
            )
    return result

"""Turn a TripPlan into the two output formats the project asks for:
clean JSON for programs, and human-readable text for people.
"""

from __future__ import annotations

import json

from .schemas import FlightOption, TripPlan
from .utils import format_duration, format_inr, short_date_range

TIME_LABELS = {"morning": "Morning", "afternoon": "Afternoon", "evening": "Evening", "any": "Flexible"}


def plan_to_json(plan: TripPlan) -> str:
    return json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False)


def _flight_line(label: str, option: FlightOption, travellers: int) -> str:
    stops = "non-stop" if option.stops == 0 else f"1 stop via {option.via}"
    arrival = option.arrival_time + (" (+1 day)" if option.arrives_next_day else "")
    return (f"- **{label}:** {option.airline_label} {' + '.join(option.flight_numbers)}, "
            f"departs {option.source} {option.departure_time}, arrives {option.destination} {arrival} "
            f"({format_duration(option.total_duration_minutes)}, {stops}). "
            f"{format_inr(option.price_per_person_inr)} per person, "
            f"{format_inr(option.price_per_person_inr * travellers)} for {travellers}.")


def _weather_line(day) -> str:
    weather = day.weather
    if weather is None or weather.source == "unavailable":
        return f"- Day {day.day_number} ({day.date:%a %d %b}): weather data unavailable."
    parts = [weather.condition]
    if weather.temp_max_c is not None and weather.temp_min_c is not None:
        parts.append(f"{weather.temp_max_c:.0f} / {weather.temp_min_c:.0f} degrees C")
    if weather.rain_probability_pct is not None:
        parts.append(f"rain chance {weather.rain_probability_pct}%")
    elif weather.rain_mm is not None:
        parts.append(f"rain {weather.rain_mm} mm")
    suffix = " (last year's weather on this date)" if weather.source == "last_year_same_dates" else ""
    return f"- Day {day.day_number} ({day.date:%a %d %b}): {', '.join(parts)}{suffix}. {weather.advisory}"


def plan_to_markdown(plan: TripPlan) -> str:
    """A readable itinerary: summary, flights, hotel, weather, day plan, budget and reasoning."""
    out: list[str] = []
    dates = short_date_range(plan.start_date, plan.end_date)
    out.append(f"# Your {plan.num_days}-Day Trip to {plan.destination} ({dates})")
    out.append(f"{plan.origin} to {plan.destination}, {plan.travellers} "
               f"traveller{'s' if plan.travellers > 1 else ''}, {plan.travel_style} style.")
    out.append("")
    out.append(plan.summary)

    out += ["", "## Flights"]
    out.append(_flight_line("Outbound", plan.outbound, plan.travellers))
    if plan.return_flight:
        out.append(_flight_line("Return", plan.return_flight, plan.travellers))

    hotel = plan.hotel
    out += ["", "## Hotel",
            f"- **{hotel.name}**, {hotel.area} ({hotel.stars}-star, guest rating {hotel.rating}/5)",
            f"- {format_inr(hotel.price_per_night_inr)} per night x {plan.nights} nights x {plan.rooms} "
            f"room{'s' if plan.rooms > 1 else ''} = {format_inr(plan.budget.hotel_inr)}"]
    if hotel.amenities:
        out.append(f"- Amenities: {', '.join(hotel.amenities)}")

    out += ["", "## Weather"]
    out += [_weather_line(day) for day in plan.days]

    out += ["", "## Day-wise itinerary"]
    for day in plan.days:
        out += ["", f"### Day {day.day_number} - {day.date:%A %d %b}: {day.theme}"]
        if day.note:
            out.append(f"_{day.note}_")
        if not day.activities:
            out.append("- No fixed sights planned.")
        for activity in day.activities:
            fee = "free" if activity.entry_fee_inr == 0 else f"{format_inr(activity.entry_fee_inr)} per person"
            out.append(f"- **{TIME_LABELS[activity.time_of_day]}:** {activity.name} "
                       f"({activity.category}, about {activity.duration_hours:g} h, {fee}, rated {activity.rating}). "
                       f"{activity.description}")

    budget = plan.budget
    out += ["", "## Estimated budget", "", "| Item | Details | Amount |", "| --- | --- | ---: |"]
    for line in budget.lines:
        out.append(f"| {line.label} | {line.detail} | {format_inr(line.amount_inr)} |")
    out.append(f"| **Total** | {format_inr(budget.per_person_inr)} per person | **{format_inr(budget.total_inr)}** |")
    if budget.budget_limit_inr:
        verdict = (f"{format_inr(budget.balance_inr)} under" if budget.within_budget
                   else f"{format_inr(-(budget.balance_inr or 0))} over")
        out += ["", f"Your budget was {format_inr(budget.budget_limit_inr)}: this plan is {verdict}."]

    if plan.reasoning:
        out += ["", "## Why these choices"] + [f"- {point}" for point in plan.reasoning]
    if plan.tips:
        out += ["", "## Travel tips"] + [f"- {tip}" for tip in plan.tips]
    if plan.warnings:
        out += ["", "## Notes"] + [f"- {warning}" for warning in plan.warnings]
    out += ["", "_Fares, hotel rates and entry fees are indicative planning estimates, not live prices._", ""]
    return "\n".join(out)

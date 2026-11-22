"""Flight, hotel, attraction and budget logic."""

import datetime as dt

import pytest

from travel_agent import config
from travel_agent.data_loader import get_dataset
from travel_agent.exceptions import PlanningError, UnknownCityError
from travel_agent.tools import budget, flights, hotels, places
from travel_agent.utils import (
    format_duration,
    format_inr,
    parse_date,
    same_day_last_year,
    short_date_range,
    time_to_minutes,
)

FRIDAY = dt.date(
    2027, 2, 12
)  # a Friday, far from "today" so tests never depend on the clock


# --------------------------------------------------------------------------- utils


@pytest.mark.parametrize(
    "amount,text",
    [
        (0, "₹0"),
        (950, "₹950"),
        (4800, "₹4,800"),
        (13700, "₹13,700"),
        (100000, "₹1,00,000"),
        (1234567, "₹12,34,567"),
        (-2500, "-₹2,500"),
        (None, "-"),
    ],
)
def test_format_inr_uses_indian_grouping(amount, text):
    assert format_inr(amount) == text


def test_date_and_time_helpers():
    assert parse_date("2027-02-12") == FRIDAY
    assert parse_date("12/02/2027") == FRIDAY
    with pytest.raises(ValueError):
        parse_date("next friday")
    assert time_to_minutes("2:05 PM") == 14 * 60 + 5
    assert time_to_minutes("12:30 AM") == 30
    assert (
        format_duration(150) == "2h 30m"
        and format_duration(120) == "2h"
        and format_duration(45) == "45m"
    )
    assert (
        short_date_range(dt.date(2027, 2, 12), dt.date(2027, 2, 14)) == "12-14 Feb 2027"
    )
    assert (
        short_date_range(dt.date(2027, 2, 27), dt.date(2027, 3, 1))
        == "27 Feb - 1 Mar 2027"
    )
    assert same_day_last_year(dt.date(2028, 2, 29)) == dt.date(2027, 2, 28)


# --------------------------------------------------------------------------- flights


def test_direct_flights_are_sorted_by_the_requested_criterion():
    cheapest = flights.search_flight_options(
        "Delhi", "Mumbai", FRIDAY, "cheapest", limit=20
    )
    fastest = flights.search_flight_options(
        "Delhi", "Mumbai", FRIDAY, "fastest", limit=20
    )
    assert cheapest and all(o.stops == 0 for o in cheapest)
    prices = [o.price_per_person_inr for o in cheapest]
    assert prices == sorted(prices)
    durations = [o.total_duration_minutes for o in fastest]
    assert durations == sorted(durations)


def test_best_value_is_a_trade_off_between_fare_and_time():
    best = flights.search_flight_options(
        "Bengaluru", "Delhi", FRIDAY, "best_value", limit=1
    )[0]
    cheapest = flights.search_flight_options(
        "Bengaluru", "Delhi", FRIDAY, "cheapest", limit=1
    )[0]
    assert flights.generalised_cost(best) <= flights.generalised_cost(cheapest)


def test_flights_respect_operating_days():
    ds = get_dataset()
    partial = next(f for f in ds.flights if len(f.operating_days) < 7)
    missing_day = next(d for d in range(7) if d not in partial.operating_days)
    date_off = FRIDAY + dt.timedelta(days=(missing_day - FRIDAY.weekday()) % 7)
    options = flights.search_flight_options(
        partial.source, partial.destination, date_off, limit=50
    )
    assert partial.flight_id not in {o.option_id for o in options}


def test_connection_is_offered_when_there_is_no_direct_flight():
    options = flights.search_flight_options("Udaipur", "Srinagar", FRIDAY, "cheapest")
    assert options, "expected one-stop connections"
    for option in options:
        assert option.stops == 1 and "+" in option.option_id
        assert (
            flights.MIN_LAYOVER_MINUTES
            <= option.layover_minutes
            <= flights.MAX_LAYOVER_MINUTES
        )
        first, second = option.segments
        assert first.destination == second.source == option.via
        assert option.price_per_person_inr == first.price_inr + second.price_inr
        assert (
            option.total_duration_minutes
            == first.duration_minutes + option.layover_minutes + second.duration_minutes
        )


def test_option_ids_round_trip():
    option = flights.search_flight_options("Udaipur", "Srinagar", FRIDAY)[0]
    rebuilt = flights.get_flight_option(option.option_id)
    assert rebuilt.price_per_person_inr == option.price_per_person_inr
    assert rebuilt.total_duration_minutes == option.total_duration_minutes


def test_price_ceiling_and_errors():
    cap = 5000
    for option in flights.search_flight_options(
        "Delhi", "Goa", FRIDAY, max_price=cap, limit=20
    ):
        assert option.price_per_person_inr <= cap
    with pytest.raises(PlanningError):
        flights.search_flight_options("Delhi", "Delhi", FRIDAY)
    with pytest.raises(UnknownCityError):
        flights.search_flight_options("Delhi", "Atlantis", FRIDAY)
    with pytest.raises(PlanningError):
        flights.get_flight_option("XX0000")


def test_find_flights_tags_and_note():
    result = flights.find_flights("Delhi", "Goa", FRIDAY)
    tags = [tag for option in result["options"] for tag in option["tags"]]
    assert {"cheapest", "fastest", "best_value"} <= set(tags)
    assert result["price_basis"].startswith("INR per person")
    assert "note" in flights.find_flights("Udaipur", "Srinagar", FRIDAY)


# --------------------------------------------------------------------------- hotels


def test_hotel_filters():
    for hotel in hotels.search_hotels(
        "Goa", min_stars=4, max_price_per_night=8000, min_rating=4.1, limit=50
    ):
        assert (
            hotel.stars >= 4
            and hotel.price_per_night_inr <= 8000
            and hotel.rating >= 4.1
        )
    with_pool = hotels.search_hotels("Jaipur", amenities=["pool"], limit=50)
    assert with_pool and all("pool" in h.amenities for h in with_pool)
    assert hotels.search_hotels("Goa", max_price_per_night=100) == []


def test_hotel_sorting():
    cheap = hotels.search_hotels("Delhi", sort_by="cheapest", limit=50)
    assert [h.price_per_night_inr for h in cheap] == sorted(
        h.price_per_night_inr for h in cheap
    )
    top = hotels.search_hotels("Delhi", sort_by="rating", limit=50)
    assert [h.rating for h in top] == sorted((h.rating for h in top), reverse=True)


def test_value_score_prefers_better_rating_at_the_same_price():
    base = get_dataset().hotels[0]
    better = base.model_copy(update={"rating": min(base.rating + 0.4, 5.0)})
    assert hotels.value_score(better) > hotels.value_score(base)
    dearer = base.model_copy(
        update={"price_per_night_inr": base.price_per_night_inr * 2}
    )
    assert hotels.value_score(dearer) < hotels.value_score(base)


def test_find_hotels_reports_stay_cost():
    result = hotels.find_hotels("Goa", nights=3, rooms=2, limit=3)
    for entry in result["hotels"]:
        assert entry["stay_cost_inr"] == entry["price_per_night_inr"] * 3 * 2


# --------------------------------------------------------------------------- places


def test_interests_lift_matching_categories():
    top = places.search_places("Goa", ["beaches"], limit=5)
    assert sum(p.category == "beach" for p in top) >= 4


def test_interest_phrases_map_to_categories():
    assert places.interest_categories(
        ["Beaches", "Food & markets", "Scenic views"]
    ) >= {"beach", "food", "shopping", "scenic"}
    assert places.interest_categories(None) == set()


@pytest.mark.parametrize(
    "city,days,first,last",
    [("Goa", 4, 4, 3), ("Delhi", 3, 5, 4), ("Udaipur", 5, 6, 5), ("Mumbai", 7, 8, 8)],
)
def test_day_groups_fit_the_time_available(city, days, first, last):
    groups = places.group_places_by_day(city, days, ["heritage"], first, last)
    capacities = places.day_capacities(
        days, first, last, config.SIGHTSEEING_HOURS_PER_DAY
    )
    centre = places.resolve_city(city)
    assert len(groups) == days
    for group, capacity in zip(groups, capacities):
        assert places.cluster_hours(group, centre) <= capacity + 1e-6
    everything = [p.place_id for g in groups for p in g]
    assert len(everything) == len(set(everything)), "a sight was planned twice"


def test_a_day_with_no_time_stays_empty():
    groups = places.group_places_by_day(
        "Goa", 3, None, first_day_hours=0, last_day_hours=0
    )
    assert groups[0] == [] and groups[2] == [] and groups[1]


def test_excursions_get_their_own_day():
    groups = places.group_places_by_day("Udaipur", 4, None, 4, 4)
    kumbhalgarh_day = next(
        g for g in groups if any(p.name == "Kumbhalgarh Fort" for p in g)
    )
    assert all(
        p.name in {"Kumbhalgarh Fort", "Ranakpur Jain Temple"} for p in kumbhalgarh_day
    )


def test_sights_within_a_day_run_morning_to_evening():
    order = {"morning": 0, "afternoon": 1, "any": 1, "evening": 2}
    for day in places.group_places_by_day("Delhi", 3, None, 8, 8):
        slots = [order[p.best_time] for p in day]
        assert slots == sorted(slots)


# --------------------------------------------------------------------------- budget


def test_budget_arithmetic():
    outbound = flights.get_flight_option(
        flights.search_flight_options("Delhi", "Goa", FRIDAY)[0].option_id
    )
    back = flights.get_flight_option(
        flights.search_flight_options("Goa", "Delhi", FRIDAY + dt.timedelta(days=2))[
            0
        ].option_id
    )
    hotel = hotels.search_hotels("Goa", limit=1)[0]
    sights = places.search_places("Goa", limit=3)
    result = budget.compute_budget(
        outbound=outbound,
        return_flight=back,
        hotel=hotel,
        nights=2,
        rooms=1,
        travellers=2,
        num_days=3,
        travel_style="comfort",
        places=sights,
        budget_limit=60000,
    )
    assert (
        result.flights_inr
        == (outbound.price_per_person_inr + back.price_per_person_inr) * 2
    )
    assert result.hotel_inr == hotel.price_per_night_inr * 2
    assert result.food_and_local_inr == config.DAILY_LOCAL_SPEND["comfort"] * 2 * 3
    assert result.attractions_inr == sum(p.entry_fee_inr for p in sights) * 2
    assert (
        result.total_inr
        == result.flights_inr
        + result.hotel_inr
        + result.food_and_local_inr
        + result.attractions_inr
    )
    assert result.per_person_inr == round(result.total_inr / 2)
    assert result.balance_inr == 60000 - result.total_inr and result.within_budget == (
        result.total_inr <= 60000
    )
    assert sum(line.amount_inr for line in result.lines) == result.total_inr


def test_budget_without_return_flight_or_limit():
    outbound = flights.search_flight_options("Delhi", "Goa", FRIDAY)[0]
    hotel = hotels.search_hotels("Goa", limit=1)[0]
    result = budget.compute_budget(
        outbound=outbound,
        return_flight=None,
        hotel=hotel,
        nights=2,
        rooms=1,
        travellers=1,
        num_days=3,
        travel_style="budget",
        places=[],
    )
    assert result.flights_inr == outbound.price_per_person_inr
    assert result.within_budget is None and result.balance_inr is None


def test_estimate_from_ids_flags_an_over_budget_plan():
    outbound = flights.search_flight_options("Delhi", "Goa", FRIDAY)[0]
    hotel = hotels.search_hotels("Goa", limit=1)[0]
    result = budget.estimate_budget_from_ids(
        outbound.option_id, hotel.hotel_id, 3, 2, "luxury", budget_inr=5000
    )
    assert result["within_budget"] is False and "advice" in result
    assert result["rooms"] == 1
    with pytest.raises(PlanningError):
        budget.estimate_budget_from_ids("nope", hotel.hotel_id, 3, 2)

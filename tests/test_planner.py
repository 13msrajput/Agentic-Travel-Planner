"""The rule-based planner, the assembler and the exports, end to end."""

import datetime as dt
import json

import pytest

from travel_agent import config, rule_based
from travel_agent.assembler import assemble_plan
from travel_agent.exceptions import PlanningError
from travel_agent.export import plan_to_json, plan_to_markdown
from travel_agent.planner import EngineConfig, default_engine, plan_trip
from travel_agent.schemas import DayDraft, TripPlan, TripRequest
from travel_agent.tools import flights, hotels, places

SCENARIOS = [
    dict(
        origin="Delhi",
        destination="Goa",
        num_days=3,
        travellers=2,
        travel_style="comfort",
        interests=["beaches"],
    ),
    dict(
        origin="Mumbai",
        destination="Jaipur",
        num_days=5,
        travellers=4,
        travel_style="budget",
        interests=["heritage", "food"],
    ),
    dict(
        origin="Bengaluru",
        destination="Varanasi",
        num_days=4,
        travellers=1,
        travel_style="luxury",
        interests=["spiritual"],
    ),
    dict(
        origin="Kolkata",
        destination="Srinagar",
        num_days=7,
        travellers=3,
        travel_style="comfort",
        interests=[],
    ),
    dict(
        origin="Udaipur",
        destination="Amritsar",
        num_days=3,
        travellers=2,
        travel_style="budget",
        interests=["food"],
    ),  # needs a connection
    dict(
        origin="Chennai",
        destination="Kochi",
        num_days=3,
        travellers=2,
        travel_style="comfort",
        interests=["nature"],
        include_return_flight=False,
    ),
]


def make_request(next_week, **overrides) -> TripRequest:
    fields = dict(start_date=next_week, **overrides)
    return TripRequest(**fields)


@pytest.mark.parametrize(
    "scenario", SCENARIOS, ids=lambda s: f"{s['origin']}-{s['destination']}"
)
def test_rule_based_plan_is_complete_and_consistent(
    scenario, next_week, online_weather
):
    request = make_request(next_week, **scenario)
    plan = plan_trip(request, EngineConfig())

    assert isinstance(plan, TripPlan)
    assert plan.origin == request.origin and plan.destination == request.destination
    assert plan.num_days == request.num_days and len(plan.days) == request.num_days
    assert plan.end_date == request.end_date and plan.nights == request.num_days - 1
    assert plan.rooms == request.rooms
    assert [d.date for d in plan.days] == [
        next_week + dt.timedelta(days=i) for i in range(request.num_days)
    ]

    assert (
        plan.outbound.source == request.origin
        and plan.outbound.destination == request.destination
    )
    if request.include_return_flight:
        assert plan.return_flight.source == request.destination
    else:
        assert plan.return_flight is None
    assert plan.hotel.city == request.destination

    sights = [a.place_id for d in plan.days for a in d.activities]
    assert sights and len(sights) == len(set(sights))
    assert all(
        d.weather is not None and d.weather.source == "forecast" for d in plan.days
    )

    budget = plan.budget
    assert budget.total_inr == sum(line.amount_inr for line in budget.lines)
    assert (
        budget.total_inr
        == budget.flights_inr
        + budget.hotel_inr
        + budget.food_and_local_inr
        + budget.attractions_inr
    )
    assert plan.reasoning and plan.summary and plan.tips
    json.dumps(plan.model_dump(mode="json"))  # must be serialisable


def test_budget_drives_the_hotel_choice(next_week, online_weather):
    base = dict(
        origin="Delhi",
        destination="Goa",
        num_days=4,
        travellers=2,
        travel_style="comfort",
        interests=["beaches"],
    )
    relaxed = plan_trip(make_request(next_week, **base), EngineConfig())
    tight = plan_trip(make_request(next_week, budget_inr=50000, **base), EngineConfig())
    assert tight.budget.total_inr <= 50000 and tight.budget.within_budget is True
    assert tight.hotel.price_per_night_inr < relaxed.hotel.price_per_night_inr


def test_impossible_budget_still_returns_a_plan_with_a_warning(
    next_week, online_weather
):
    request = make_request(
        next_week,
        origin="Delhi",
        destination="Goa",
        num_days=4,
        travellers=3,
        budget_inr=15000,
    )
    plan = plan_trip(request, EngineConfig())
    assert plan.budget.within_budget is False
    assert any("over your budget" in w for w in plan.warnings)


def test_luxury_prefers_five_star_when_money_allows(next_week, online_weather):
    plan = plan_trip(
        make_request(
            next_week, origin="Delhi", destination="Jaipur", travel_style="luxury"
        ),
        EngineConfig(),
    )
    assert plan.hotel.stars == 5


def test_offline_weather_does_not_stop_the_plan(next_week):
    plan = plan_trip(
        make_request(next_week, origin="Delhi", destination="Goa"), EngineConfig()
    )
    assert all(d.weather.source == "unavailable" for d in plan.days)
    assert any("Weather data could not be fetched" in w for w in plan.warnings)


def test_trip_beyond_the_forecast_says_so(online_weather):
    far = dt.date.today() + dt.timedelta(days=90)
    plan = plan_trip(
        TripRequest(origin="Delhi", destination="Goa", start_date=far), EngineConfig()
    )
    assert any("last year" in w for w in plan.warnings)


def test_same_city_is_rejected(next_week):
    with pytest.raises(PlanningError):
        plan_trip(
            make_request(next_week, origin="Delhi", destination="New Delhi"),
            EngineConfig(),
        )


def test_request_validation():
    with pytest.raises(ValueError):
        TripRequest(
            origin="Delhi", destination="Goa", start_date=dt.date.today(), num_days=2
        )
    with pytest.raises(ValueError):
        TripRequest(origin="  ", destination="Goa", start_date=dt.date.today())
    assert (
        TripRequest(
            origin="Delhi", destination="Goa", start_date=dt.date.today(), budget_inr=0
        ).budget_inr
        is None
    )


# ----------------------------------------------------------------------- time on the first and last day


def test_arrival_and_departure_times_shape_the_first_and_last_day(next_week):
    early = flights.search_flight_options(
        "Delhi", "Goa", next_week, "fastest", limit=20
    )
    by_arrival = sorted(early, key=lambda o: o.arrival_minutes)
    soonest, latest = by_arrival[0], by_arrival[-1]
    assert rule_based.first_day_hours(soonest) >= rule_based.first_day_hours(latest)
    assert rule_based.last_day_hours(None) == config.SIGHTSEEING_HOURS_PER_DAY
    leaves = sorted(
        flights.search_flight_options("Goa", "Delhi", next_week, "fastest", limit=20),
        key=lambda o: o.departure_minutes,
    )
    assert rule_based.last_day_hours(leaves[0]) <= rule_based.last_day_hours(leaves[-1])


# ----------------------------------------------------------------------- assembler


@pytest.fixture
def good_draft(next_week, online_weather):
    return rule_based.build_draft(
        make_request(
            next_week, origin="Delhi", destination="Jaipur", num_days=3, travellers=2
        )
    )


def test_assembler_rejects_a_flight_on_the_wrong_route(good_draft):
    wrong = flights.search_flight_options(
        "Delhi", "Goa", dt.date.fromisoformat(good_draft.start_date)
    )[0]
    bad = good_draft.model_copy(update={"outbound_flight_id": wrong.option_id})
    with pytest.raises(PlanningError, match="not Delhi to Jaipur"):
        assemble_plan(bad, engine="test")


def test_assembler_rejects_a_hotel_in_another_city(good_draft):
    other = hotels.search_hotels("Goa", limit=1)[0]
    with pytest.raises(PlanningError, match="not Jaipur"):
        assemble_plan(
            good_draft.model_copy(update={"hotel_id": other.hotel_id}), engine="test"
        )


def test_assembler_rejects_unknown_ids(good_draft):
    with pytest.raises(PlanningError):
        assemble_plan(
            good_draft.model_copy(update={"hotel_id": "H-NOPE-01"}), engine="test"
        )
    with pytest.raises(PlanningError):
        assemble_plan(
            good_draft.model_copy(update={"outbound_flight_id": "ZZ999"}), engine="test"
        )


def test_assembler_repairs_bad_places_and_missing_days(good_draft):
    goa_place = places.search_places("Goa", limit=1)[0]
    real = good_draft.days[0].place_ids[0]
    days = [
        DayDraft(
            day=1,
            theme="Day one",
            place_ids=[real, real, "P-FAKE-99", goa_place.place_id],
        )
    ]  # day 2 and 3 missing
    plan = assemble_plan(good_draft.model_copy(update={"days": days}), engine="test")
    assert len(plan.days) == 3
    assert [a.place_id for a in plan.days[0].activities] == [
        real
    ]  # duplicate, unknown and foreign dropped
    assert (
        plan.days[1].activities == []
        and plan.days[1].theme == "Leisure and local exploring"
    )
    assert (
        sum("unknown place" in w for w in plan.warnings) == 1
        and sum("not in Jaipur" in w for w in plan.warnings) == 1
    )


def test_assembler_recomputes_numbers_instead_of_trusting_the_draft(good_draft):
    plan = assemble_plan(good_draft, engine="test")
    expected = (
        plan.outbound.price_per_person_inr + plan.return_flight.price_per_person_inr
    ) * plan.travellers
    assert plan.budget.flights_inr == expected
    assert (
        plan.budget.hotel_inr
        == plan.hotel.price_per_night_inr * plan.nights * plan.rooms
    )


def test_assembler_rejects_an_unsupported_trip_length(good_draft):
    with pytest.raises(PlanningError, match="days long"):
        assemble_plan(good_draft.model_copy(update={"num_days": 12}), engine="test")


def test_long_model_text_is_trimmed(good_draft):
    noisy = good_draft.model_copy(
        update={"reasoning": ["x" * 5000] + [""] + ["ok"] * 20, "tips": ["tip"] * 20}
    )
    plan = assemble_plan(noisy, engine="test")
    assert (
        len(plan.reasoning[0]) <= 600
        and len(plan.reasoning) <= 6
        and len(plan.tips) <= 5
    )


# ----------------------------------------------------------------------- export


def test_markdown_export_has_every_section(next_week, online_weather):
    plan = plan_trip(
        make_request(
            next_week,
            origin="Delhi",
            destination="Goa",
            num_days=3,
            travellers=2,
            budget_inr=60000,
            interests=["beaches"],
        ),
        EngineConfig(),
    )
    text = plan_to_markdown(plan)
    for heading in (
        "# Your 3-Day Trip to Goa",
        "## Flights",
        "## Hotel",
        "## Weather",
        "## Day-wise itinerary",
        "## Estimated budget",
        "## Why these choices",
        "## Travel tips",
    ):
        assert heading in text
    assert plan.hotel.name in text and plan.outbound.flight_numbers[0] in text
    assert "indicative" in text


def test_json_export_round_trips(next_week, online_weather):
    plan = plan_trip(
        make_request(next_week, origin="Mumbai", destination="Kochi"), EngineConfig()
    )
    restored = TripPlan.model_validate_json(plan_to_json(plan))
    assert restored.budget.total_inr == plan.budget.total_inr
    assert restored.outbound.option_id == plan.outbound.option_id


def test_default_engine_falls_back_to_rule_based_without_keys(monkeypatch):
    for info in config.PROVIDERS.values():
        monkeypatch.delenv(info.env_key, raising=False)
    assert default_engine().is_rule_based
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert default_engine().provider == "groq"


def test_paid_attractions_are_dropped_when_that_is_the_only_way_to_fit(
    next_week, online_weather
):
    base = dict(
        origin="Delhi",
        destination="Goa",
        num_days=4,
        travellers=2,
        travel_style="budget",
        interests=["beaches", "adventure"],
    )
    cheapest = plan_trip(
        make_request(next_week, budget_inr=1000, **base), EngineConfig()
    )  # nothing fits
    assert cheapest.budget.within_budget is False
    assert any(
        a.entry_fee_inr > 0 for d in cheapest.days for a in d.activities
    ), "scenario needs paid sights"

    squeezed = plan_trip(
        make_request(next_week, budget_inr=cheapest.budget.total_inr - 1, **base),
        EngineConfig(),
    )
    assert squeezed.budget.within_budget is True
    assert all(a.entry_fee_inr == 0 for d in squeezed.days for a in d.activities)
    assert any("left out" in point for point in squeezed.reasoning)

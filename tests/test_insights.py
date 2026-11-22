"""Quality checks, route metrics, insights, alternatives and what-if changes."""

import pytest

from travel_agent import insights, refine
from travel_agent.data_loader import get_dataset
from travel_agent.exceptions import PlanningError
from travel_agent.planner import EngineConfig, plan_trip
from travel_agent.schemas import PlannedActivity, TripRequest


@pytest.fixture
def plan(next_week, online_weather):
    return plan_trip(
        TripRequest(
            origin="Delhi",
            destination="Goa",
            start_date=next_week,
            num_days=4,
            travellers=2,
            budget_inr=80000,
            interests=["beaches", "food"],
        ),
        EngineConfig(),
    )


def activity_for(place_id: str) -> PlannedActivity:
    p = get_dataset().places_by_id[place_id]
    return PlannedActivity(
        place_id=p.place_id,
        name=p.name,
        category=p.category,
        time_of_day=p.best_time,
        duration_hours=p.avg_visit_hours,
        entry_fee_inr=p.entry_fee_inr,
        rating=p.rating,
        description=p.description,
        latitude=p.latitude,
        longitude=p.longitude,
    )


def check(checks, title_part):
    return next(c for c in checks if title_part in c.title)


# ----------------------------------------------------------------------- checks


def test_a_normal_plan_passes_every_check(plan):
    checks = insights.verify_plan(plan)
    assert len(checks) == 9 and len({c.title for c in checks}) == 9
    assert {c.status for c in checks} == {"pass"}, [
        (c.title, c.detail) for c in checks if c.status != "pass"
    ]
    assert insights.summarise_checks(checks) == (9, 0, 0)


def test_budget_check_only_appears_when_there_is_a_limit(next_week, online_weather):
    plan = plan_trip(
        TripRequest(origin="Delhi", destination="Goa", start_date=next_week),
        EngineConfig(),
    )
    assert not any(
        "budget" in c.title.lower() and "Within" in c.title
        for c in insights.verify_plan(plan)
    )


def test_checks_catch_a_tampered_total(plan):
    forged = plan.model_copy(
        update={
            "budget": plan.budget.model_copy(
                update={"total_inr": plan.budget.total_inr + 1}
            )
        }
    )
    result = check(insights.verify_plan(forged), "Budget adds up")
    assert result.status == "fail" and "Recomputed" in result.detail


def test_checks_catch_a_tampered_price(plan):
    cheaper = plan.hotel.model_copy(
        update={"price_per_night_inr": plan.hotel.price_per_night_inr - 100}
    )
    result = check(
        insights.verify_plan(plan.model_copy(update={"hotel": cheaper})),
        "Prices come from",
    )
    assert result.status == "fail" and plan.hotel.hotel_id in result.detail


def test_checks_catch_a_repeated_sight(plan):
    first = plan.days[0].activities[0]
    days = list(plan.days)
    days[1] = days[1].model_copy(update={"activities": [first] + days[1].activities})
    assert (
        check(
            insights.verify_plan(plan.model_copy(update={"days": days})), "repeated"
        ).status
        == "fail"
    )


def test_checks_flag_an_overfull_arrival_day(plan):
    city_places = [p.place_id for p in get_dataset().places_by_city["Goa"]]
    crowded = plan.days[0].model_copy(
        update={"activities": [activity_for(i) for i in city_places]}
    )
    result = check(
        insights.verify_plan(
            plan.model_copy(update={"days": [crowded] + plan.days[1:]})
        ),
        "time available",
    )
    assert result.status == "note" and "day 1" in result.detail


def test_over_budget_is_reported_as_a_failure(next_week, online_weather):
    plan = plan_trip(
        TripRequest(
            origin="Delhi",
            destination="Goa",
            start_date=next_week,
            travellers=3,
            budget_inr=10000,
        ),
        EngineConfig(),
    )
    result = check(insights.verify_plan(plan), "Within your budget")
    assert result.status == "fail" and "over" in result.detail


def test_weather_check_distinguishes_live_historic_and_missing(
    next_week, online_weather, monkeypatch
):
    plan = plan_trip(
        TripRequest(origin="Delhi", destination="Goa", start_date=next_week),
        EngineConfig(),
    )
    assert check(insights.verify_plan(plan), "Weather").status == "pass"
    gone = [d.model_copy(update={"weather": None}) for d in plan.days]
    assert (
        check(
            insights.verify_plan(plan.model_copy(update={"days": gone})), "Weather"
        ).status
        == "note"
    )


# ----------------------------------------------------------------------- metrics and insights


def test_day_metrics_describe_each_day(plan):
    metrics = insights.day_metrics(plan)
    assert [m.day_number for m in metrics] == [1, 2, 3, 4]
    for m, day in zip(metrics, plan.days):
        assert m.stops == len(day.activities)
        assert m.visit_hours == pytest.approx(
            sum(a.duration_hours for a in day.activities), abs=0.1
        )
        assert m.travel_km >= 0 and (m.stops > 1 or m.travel_km == 0)
        assert m.hours_used <= m.hours_available + 0.06


def test_an_excursion_day_is_recognised(next_week, online_weather):
    plan = plan_trip(
        TripRequest(
            origin="Delhi", destination="Udaipur", start_date=next_week, num_days=5
        ),
        EngineConfig(),
    )
    metrics = insights.day_metrics(plan)
    assert any(m.excursion for m in metrics)
    excursion_day = next(d for d, m in zip(plan.days, metrics) if m.excursion)
    assert any(
        a.name in {"Kumbhalgarh Fort", "Ranakpur Jain Temple"}
        for a in excursion_day.activities
    )


def test_trip_insights(plan):
    numbers = insights.trip_insights(plan)
    activities = [a for d in plan.days for a in d.activities]
    assert numbers.sights == len(activities)
    assert numbers.free_sights == sum(a.entry_fee_inr == 0 for a in activities)
    assert 0 <= numbers.top_rated_included <= numbers.top_rated_total == 5
    assert numbers.per_person_per_day_inr == round(
        plan.budget.total_inr / plan.travellers / plan.num_days
    )


# ----------------------------------------------------------------------- alternatives and what-if


def test_alternatives_exclude_the_chosen_option_and_price_the_difference(plan):
    alts = insights.alternatives(plan, limit=3)
    assert plan.hotel.hotel_id not in {a.ref for a in alts.hotels}
    assert plan.outbound.option_id not in {a.ref for a in alts.outbound}
    assert alts.hotels and alts.outbound and alts.returns


def test_every_alternative_delta_matches_the_recalculated_plan(plan):
    alts = insights.alternatives(plan, limit=3)
    for hotel in alts.hotels:
        assert (
            refine.apply_choices(plan, hotel_id=hotel.ref).budget.total_inr
            - plan.budget.total_inr
            == hotel.delta_inr
        )
    for flight in alts.outbound:
        assert (
            refine.apply_choices(plan, outbound_id=flight.ref).budget.total_inr
            - plan.budget.total_inr
            == flight.delta_inr
        )
    for flight in alts.returns:
        assert (
            refine.apply_choices(plan, return_id=flight.ref).budget.total_inr
            - plan.budget.total_inr
            == flight.delta_inr
        )


def test_changing_the_hotel_keeps_everything_else(plan):
    other = insights.alternatives(plan).hotels[0]
    updated = refine.apply_choices(plan, hotel_id=other.ref)
    assert updated.hotel.hotel_id == other.ref
    assert updated.outbound.option_id == plan.outbound.option_id
    assert [[a.place_id for a in d.activities] for d in updated.days] == [
        [a.place_id for a in d.activities] for d in plan.days
    ]
    assert updated.reasoning[-1].startswith("Your change: hotel changed to")
    assert updated.elapsed_seconds == plan.elapsed_seconds
    assert any("Applied your changes" in step for step in updated.agent_trace)


def test_changing_a_flight_rewrites_the_matching_day_note(plan):
    other = insights.alternatives(plan).outbound[0]
    updated = refine.apply_choices(plan, outbound_id=other.ref)
    assert (
        other.label.split()[-2] in updated.days[0].note
        or other.label.split()[-1] in updated.days[0].note
    )
    assert updated.days[1].note == plan.days[1].note


def test_what_if_does_not_touch_the_network(plan, monkeypatch):
    from travel_agent.tools import weather

    def forbidden(url, params):
        raise AssertionError("the what-if path must reuse the weather already fetched")

    monkeypatch.setattr(weather, "_http_get_json", forbidden)
    refine.apply_choices(plan, hotel_id=insights.alternatives(plan).hotels[0].ref)


def test_no_change_gives_the_same_plan(plan):
    same = refine.apply_choices(plan)
    assert (
        same.budget.total_inr == plan.budget.total_inr
        and same.reasoning == plan.reasoning
    )


def test_invalid_choices_are_rejected(plan):
    jaipur_hotel = get_dataset().hotels_by_city["Jaipur"][0].hotel_id
    with pytest.raises(PlanningError):
        refine.apply_choices(plan, hotel_id=jaipur_hotel)
    with pytest.raises(PlanningError):
        refine.apply_choices(plan, outbound_id="ZZ0000")


def test_an_ai_fallback_note_survives_a_what_if(plan):
    note = "The AI planner could not complete this plan (rate limit) so it was built by the rule-based planner instead."
    noted = plan.model_copy(update={"warnings": [note]})
    updated = refine.apply_choices(
        noted, hotel_id=insights.alternatives(noted).hotels[0].ref
    )
    assert note in updated.warnings

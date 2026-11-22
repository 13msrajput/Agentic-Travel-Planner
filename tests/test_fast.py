"""Fast mode: the tools run in code and the model is called once."""

import pytest
from conftest import fake_open_meteo
from fakes import ScriptedChatModel, tool_call
from test_agent import ExplodingModel

from travel_agent import llm as llm_module
from travel_agent import planner
from travel_agent.exceptions import PlanningError
from travel_agent.fast_planner import build_draft, build_prompt, gather_candidates
from travel_agent.planner import EngineConfig, plan_trip
from travel_agent.schemas import FastChoice, TripRequest
from travel_agent.tools import weather


@pytest.fixture
def request_(next_week) -> TripRequest:
    return TripRequest(
        origin="Delhi",
        destination="Goa",
        start_date=next_week,
        num_days=3,
        travellers=2,
        budget_inr=60000,
        interests=["beaches"],
    )


def answer(candidates, **overrides) -> dict:
    """A sensible model answer: best-value flights, the first listed hotel, and wording for each day."""
    data = dict(
        outbound_flight_id=candidates.outbound[0].option_id,
        return_flight_id=(
            candidates.returns[0].option_id if candidates.returns else None
        ),
        hotel_id=candidates.hotels[0][0].hotel_id,
        days=[
            {"day": i, "theme": f"Theme {i}", "note": f"Note {i}"} for i in (1, 2, 3)
        ],
        summary="A compact Goa trip.",
        reasoning=["Chose the best value flights."],
        tips=["Carry sunscreen."],
    )
    data.update(overrides)
    return data


def use_model(monkeypatch, model):
    monkeypatch.setattr(
        planner, "create_chat_model", lambda provider, name, key, **kw: model
    )


FAST = EngineConfig(provider="groq", api_key="k")  # fast is the default mode


# ----------------------------------------------------------------------- candidates and prompt


def test_candidates_are_small_and_budget_aware(request_):
    cand = gather_candidates(request_)
    assert (
        1 <= len(cand.outbound) <= 4
        and 1 <= len(cand.returns) <= 4
        and len(cand.groups) == 3
    )
    assert 1 <= len(cand.hotels) <= 5
    fits = [fit for _, _, fit in cand.hotels]
    assert fits == sorted(fits, reverse=True), "hotels that fit the budget come first"
    assert all(total <= 60000 for _, total, fit in cand.hotels if fit)


def test_prompt_contains_every_list_and_stays_small(request_, online_weather):
    from travel_agent.tools.weather import get_weather

    cand = gather_candidates(request_)
    prompt = build_prompt(request_, cand, get_weather("Goa", request_.start_date, 3))
    for part in (
        "OUTBOUND FLIGHTS",
        "RETURN FLIGHTS",
        "HOTELS",
        "WEATHER",
        "SIGHTS PER DAY",
        cand.outbound[0].option_id,
        cand.hotels[0][0].hotel_id,
        "fits budget",
        "best_value",
    ):
        assert part in prompt
    assert len(prompt) < 6000, len(prompt)  # roughly 1,500 tokens


def test_prompt_without_a_budget_or_weather(request_):
    open_ended = request_.model_copy(
        update={"budget_inr": None, "include_return_flight": False}
    )
    cand = gather_candidates(open_ended)
    prompt = build_prompt(open_ended, cand, None)
    assert "fits budget" not in prompt and "over budget" not in prompt
    assert "none needed" in prompt and "weather data is not available" in prompt


# ----------------------------------------------------------------------- the full path


def test_fast_mode_makes_one_model_call_and_one_weather_request(request_, monkeypatch):
    cand = gather_candidates(request_)
    model = ScriptedChatModel(script=[tool_call("FastChoice", answer(cand), "f1")])
    use_model(monkeypatch, model)
    requests = []

    def counting(url, params):
        requests.append(url)
        return fake_open_meteo(url, params)

    monkeypatch.setattr(weather, "_http_get_json", counting)
    events = []
    plan = plan_trip(request_, FAST, progress=events.append)

    assert model.cursor == 1, "exactly one model call"
    assert (
        len(requests) == 1
    ), "weather is fetched once, in parallel, and reused by the assembler"
    assert plan.engine == "AI fast planner (Groq, openai/gpt-oss-120b)"
    assert [d.theme for d in plan.days] == ["Theme 1", "Theme 2", "Theme 3"]
    assert plan.days[1].note == "Note 2" and plan.summary == "A compact Goa trip."
    assert plan.reasoning == ["Chose the best value flights."] and plan.tips == [
        "Carry sunscreen."
    ]
    assert plan.elapsed_seconds is not None and plan.elapsed_seconds < 5
    assert all(d.weather and d.weather.source == "forecast" for d in plan.days)
    assert any("Asking the model" in e for e in events) and len(plan.agent_trace) == 3


def test_the_model_can_pick_a_different_listed_hotel_and_flight(
    request_, online_weather, monkeypatch
):
    cand = gather_candidates(request_)
    other_hotel = cand.hotels[-1][0]
    other_return = cand.returns[-1]
    model = ScriptedChatModel(
        script=[
            tool_call(
                "FastChoice",
                answer(
                    cand,
                    hotel_id=other_hotel.hotel_id,
                    return_flight_id=other_return.option_id,
                ),
                "f1",
            )
        ]
    )
    use_model(monkeypatch, model)
    plan = plan_trip(request_, FAST)
    assert plan.hotel.hotel_id == other_hotel.hotel_id
    assert plan.return_flight.option_id == other_return.option_id


def test_wording_is_kept_only_for_days_whose_sights_did_not_change(
    request_, online_weather
):
    cand = gather_candidates(request_)
    for other in cand.returns[1:]:
        choice = FastChoice.model_validate(
            answer(cand, return_flight_id=other.option_id)
        )
        draft = build_draft(request_, cand, choice)
        for index, day in enumerate(draft.days):
            same_sights = day.place_ids == [p.place_id for p in cand.groups[index]]
            assert (day.theme == f"Theme {index + 1}") == same_sights


def test_missing_or_unneeded_return_flight_is_handled(request_):
    cand = gather_candidates(request_)
    no_return_given = FastChoice.model_validate(answer(cand, return_flight_id=None))
    assert (
        build_draft(request_, cand, no_return_given).return_flight_id
        == cand.returns[0].option_id
    )
    one_way = request_.model_copy(update={"include_return_flight": False})
    cand_one_way = gather_candidates(one_way)
    stray = FastChoice.model_validate(answer(cand_one_way, return_flight_id="6E1234"))
    assert build_draft(one_way, cand_one_way, stray).return_flight_id is None


# ----------------------------------------------------------------------- bad answers fall back


@pytest.mark.parametrize(
    "bad,expected",
    [
        ({"hotel_id": "H-GOI-99"}, "not on the list"),
        ({"outbound_flight_id": "ZZ0000"}, "not on the list"),
        ({"return_flight_id": "ZZ0000"}, "not on the list"),
    ],
)
def test_choices_outside_the_lists_trigger_the_fallback(
    request_, online_weather, monkeypatch, bad, expected
):
    cand = gather_candidates(request_)
    use_model(
        monkeypatch,
        ScriptedChatModel(script=[tool_call("FastChoice", answer(cand, **bad), "f1")]),
    )
    plan = plan_trip(request_, FAST)
    assert plan.engine == "Rule-based planner (fallback)"
    assert any(expected in w for w in plan.warnings)
    assert plan.hotel and plan.days


def test_a_failing_provider_falls_back_quickly(request_, online_weather, monkeypatch):
    use_model(monkeypatch, ExplodingModel(message="Error code: 429 rate limit reached"))
    plan = plan_trip(request_, FAST)
    assert plan.engine == "Rule-based planner (fallback)"
    assert any("rate limit" in w for w in plan.warnings)
    assert plan.elapsed_seconds < 5


def test_without_fallback_the_error_is_raised(request_, online_weather, monkeypatch):
    use_model(monkeypatch, ExplodingModel(message="Error code: 401 invalid api key"))
    with pytest.raises(PlanningError, match="API key was rejected"):
        plan_trip(request_, FAST, allow_fallback=False)


def test_no_flights_is_a_clear_error_not_a_crash(next_week, online_weather):
    request = TripRequest(origin="Delhi", destination="Delhi", start_date=next_week)
    with pytest.raises(PlanningError, match="same city"):
        gather_candidates(request)


# ----------------------------------------------------------------------- model settings


def test_fast_clients_do_not_retry_and_use_low_reasoning_effort():
    groq = llm_module.create_chat_model("groq", "openai/gpt-oss-20b", "k", fast=True)
    assert groq.max_retries == 0 and groq.reasoning_effort == "low"
    slow = llm_module.create_chat_model("groq", "openai/gpt-oss-20b", "k", fast=False)
    assert slow.max_retries == 2
    gpt5 = llm_module.create_chat_model("openai", "gpt-5.4-mini", "k", fast=True)
    assert gpt5.reasoning_effort == "low"
    older = llm_module.create_chat_model("openai", "gpt-4o-mini", "k", fast=True)
    assert older.reasoning_effort is None
    other = llm_module.create_chat_model("groq", "some-other-model", "k", fast=True)
    assert other.reasoning_effort is None

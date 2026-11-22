"""The LangChain agent, exercised with a scripted model so no API key or network is needed."""

import datetime as dt
import json

import pytest
from fakes import ScriptedChatModel, tool_call
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult

from travel_agent import planner, rule_based
from travel_agent.agent import friendly_error, parse_trip_request, run_planning_agent
from travel_agent.exceptions import (
    IncompleteRequestError,
    LLMConfigurationError,
    PlanningError,
)
from travel_agent.planner import EngineConfig, plan_from_text, plan_trip
from travel_agent.schemas import TripRequest
from travel_agent.tools.langchain_tools import get_langchain_tools


class ExplodingModel(BaseChatModel):
    """Stands in for a provider that rejects every call."""

    message: str = "Error code: 401 - invalid api key"

    @property
    def _llm_type(self) -> str:
        return "exploding"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise RuntimeError(self.message)


@pytest.fixture
def request_(next_week) -> TripRequest:
    return TripRequest(
        origin="Delhi",
        destination="Jaipur",
        start_date=next_week,
        num_days=3,
        travellers=2,
        budget_inr=45000,
        interests=["heritage"],
    )


def scripted_run(
    request_: TripRequest,
    draft_overrides: dict | None = None,
    extra_first_calls: list | None = None,
):
    """A script that behaves like a model working through the workflow, ending with the given decision."""
    draft = rule_based.build_draft(request_)
    if draft_overrides:
        draft = draft.model_copy(update=draft_overrides)
    day = request_.start_date.isoformat()
    script = list(extra_first_calls or []) + [
        tool_call(
            "search_flights",
            {"source": "Delhi", "destination": "Jaipur", "travel_date": day},
            "a1",
        ),
        tool_call("recommend_hotels", {"city": "Jaipur", "min_stars": 3}, "a2"),
        tool_call(
            "get_weather_forecast",
            {"city": "Jaipur", "start_date": day, "num_days": 3},
            "a3",
        ),
        tool_call(
            "group_places_by_day",
            {"city": "Jaipur", "num_days": 3, "interests": ["heritage"]},
            "a4",
        ),
        tool_call(
            "estimate_trip_budget",
            {
                "outbound_flight_id": draft.outbound_flight_id,
                "hotel_id": draft.hotel_id,
                "num_days": 3,
                "travellers": 2,
                "budget_inr": 45000,
            },
            "a5",
        ),
        tool_call("TripDraft", draft.model_dump(), "a6"),
    ]
    return ScriptedChatModel(script=script), draft


# ----------------------------------------------------------------------- the agent loop


def test_agent_loop_runs_tools_and_returns_the_structured_decision(
    request_, online_weather
):
    llm, expected = scripted_run(request_)
    events = []
    run = run_planning_agent(request_, llm, progress=events.append)
    assert (
        run.draft.hotel_id == expected.hotel_id
        and run.draft.outbound_flight_id == expected.outbound_flight_id
    )
    assert len(run.draft.days) == 3
    names = " ".join(run.trace)
    for tool in (
        "search_flights",
        "recommend_hotels",
        "get_weather_forecast",
        "group_places_by_day",
        "estimate_trip_budget",
    ):
        assert tool in names
    assert run.trace[-1] == "Writing the final itinerary"
    assert events[0] == "Agent started" and events[1:] == run.trace


def test_agent_recovers_from_a_tool_error(request_, online_weather):
    bad_call = tool_call(
        "search_flights",
        {
            "source": "Atlantis",
            "destination": "Jaipur",
            "travel_date": request_.start_date.isoformat(),
        },
        "bad",
    )
    llm, expected = scripted_run(request_, extra_first_calls=[bad_call])
    run = run_planning_agent(request_, llm)
    assert run.draft.hotel_id == expected.hotel_id
    assert any("returned an error" in line and "Atlantis" in line for line in run.trace)


def test_full_ai_path_produces_a_verified_plan(request_, online_weather, monkeypatch):
    llm, _ = scripted_run(request_)
    monkeypatch.setattr(
        planner, "create_chat_model", lambda provider, model, key, **kw: llm
    )
    plan = plan_trip(
        request_, EngineConfig(provider="openai", api_key="sk-test", mode="agent")
    )
    assert plan.engine.startswith("AI agent (OpenAI")
    assert plan.warnings == [] or all("fallback" not in w for w in plan.warnings)
    assert any("Searching flights" in line for line in plan.agent_trace)
    assert (
        plan.budget.total_inr
        == plan.budget.flights_inr
        + plan.budget.hotel_inr
        + plan.budget.food_and_local_inr
        + plan.budget.attractions_inr
    )


# ----------------------------------------------------------------------- failure handling


def test_provider_failure_falls_back_to_the_rule_based_planner(
    request_, online_weather, monkeypatch
):
    monkeypatch.setattr(
        planner,
        "create_chat_model",
        lambda provider, model, key, **kw: ExplodingModel(),
    )
    events = []
    plan = plan_trip(
        request_, EngineConfig(provider="openai", api_key="bad"), progress=events.append
    )
    assert plan.engine == "Rule-based planner (fallback)"
    assert any("API key was rejected" in w for w in plan.warnings)
    assert any("switching to the rule-based planner" in e for e in events)
    assert plan.days and plan.hotel


def test_fallback_can_be_switched_off(request_, monkeypatch):
    monkeypatch.setattr(
        planner,
        "create_chat_model",
        lambda provider, model, key, **kw: ExplodingModel(
            message="Error code: 429 rate limit"
        ),
    )
    with pytest.raises(PlanningError, match="rate limit"):
        plan_trip(
            request_, EngineConfig(provider="openai", api_key="x"), allow_fallback=False
        )


def test_a_plan_with_the_wrong_flight_is_caught_and_replaced(
    request_, online_weather, monkeypatch
):
    from travel_agent.tools import flights

    wrong = flights.search_flight_options("Delhi", "Goa", request_.start_date)[
        0
    ].option_id
    llm, _ = scripted_run(request_, {"outbound_flight_id": wrong})
    monkeypatch.setattr(
        planner, "create_chat_model", lambda provider, model, key, **kw: llm
    )
    plan = plan_trip(request_, EngineConfig(provider="groq", api_key="x", mode="agent"))
    assert plan.engine == "Rule-based planner (fallback)"
    assert any("not Delhi to Jaipur" in w for w in plan.warnings)
    assert plan.outbound.destination == "Jaipur"


def test_missing_api_key_falls_back_with_an_explanation(
    request_, online_weather, monkeypatch
):
    from travel_agent import config

    for info in config.PROVIDERS.values():
        monkeypatch.delenv(info.env_key, raising=False)
    plan = plan_trip(request_, EngineConfig(provider="anthropic"))
    assert plan.engine == "Rule-based planner (fallback)"
    assert any("No API key for Anthropic" in w for w in plan.warnings)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Error code: 401 - Incorrect API key provided", "API key was rejected"),
        ("429 Too Many Requests: rate limit exceeded", "rate limit"),
        ("The model `gpt-9` does not exist", "model name"),
        ("Recursion limit of 40 reached", "too many steps"),
        ("Connection timed out", "could not be reached"),
    ],
)
def test_provider_errors_are_translated(message, expected):
    assert expected in friendly_error(RuntimeError(message))


# ----------------------------------------------------------------------- plain-English requests


def parse_with(
    args: dict, next_week_text: str = "", today: dt.date | None = None
) -> TripRequest:
    llm = ScriptedChatModel(script=[tool_call("ParsedRequest", args, "p1")])
    return parse_trip_request("some message", llm, today=today)


def test_plain_english_request_becomes_a_trip_request(next_week):
    request = parse_with(
        {
            "origin": "bangalore",
            "destination": "Goa",
            "start_date": next_week.isoformat(),
            "num_days": 4,
            "travellers": 2,
            "budget_inr": 60000,
            "interests": ["beaches", "food"],
            "travel_style": "comfort",
        }
    )
    assert (
        request.origin,
        request.destination,
        request.num_days,
        request.travellers,
    ) == ("Bengaluru", "Goa", 4, 2)
    assert (
        request.budget_inr == 60000
        and request.interests == ["beaches", "food"]
        and request.include_return_flight
    )


def test_defaults_and_clamping(next_week):
    request = parse_with(
        {
            "origin": "Delhi",
            "destination": "Jaipur",
            "start_date": next_week.isoformat(),
            "num_days": 12,
            "travellers": 40,
            "include_return_flight": False,
        }
    )
    assert (
        request.num_days == 7
        and request.travellers == 8
        and request.include_return_flight is False
    )
    assert "12 days" in request.notes
    assert (
        parse_with(
            {
                "origin": "Delhi",
                "destination": "Jaipur",
                "start_date": next_week.isoformat(),
            }
        ).num_days
        == 3
    )


def test_missing_essentials_are_reported(next_week):
    with pytest.raises(IncompleteRequestError) as error:
        parse_with({"origin": "Delhi", "interests": ["food"]})
    assert set(error.value.missing) == {"destination city", "start date"}


def test_unknown_city_and_past_date_are_reported(next_week):
    with pytest.raises(IncompleteRequestError, match="Supported cities"):
        parse_with(
            {
                "origin": "Delhi",
                "destination": "Atlantis",
                "start_date": next_week.isoformat(),
            }
        )
    with pytest.raises(IncompleteRequestError, match="past"):
        parse_with(
            {"origin": "Delhi", "destination": "Goa", "start_date": "2020-01-01"}
        )


def test_plain_english_needs_an_ai_engine():
    with pytest.raises(LLMConfigurationError, match="AI engine"):
        plan_from_text("3 days in Goa", EngineConfig())


def test_plain_english_end_to_end(next_week, online_weather, monkeypatch):
    request = TripRequest(
        origin="Delhi",
        destination="Jaipur",
        start_date=next_week,
        num_days=3,
        travellers=2,
    )
    parser_llm = ScriptedChatModel(
        script=[
            tool_call(
                "ParsedRequest",
                {
                    "origin": "Delhi",
                    "destination": "Jaipur",
                    "start_date": next_week.isoformat(),
                    "num_days": 3,
                    "travellers": 2,
                },
                "p",
            )
        ]
    )
    planner_llm, _ = scripted_run(request)
    models = iter([parser_llm, planner_llm])
    monkeypatch.setattr(
        planner, "create_chat_model", lambda provider, model, key, **kw: next(models)
    )
    # plan_from_text builds one model for parsing and plan_trip builds another for planning
    plan = plan_from_text(
        "3 days in Jaipur from Delhi for two",
        EngineConfig(provider="openai", api_key="k", mode="agent"),
    )
    assert plan.destination == "Jaipur" and plan.engine.startswith("AI agent")


# ----------------------------------------------------------------------- the tools themselves


def test_tools_are_documented_and_named():
    tools = get_langchain_tools()
    assert {t.name for t in tools} == {
        "list_supported_cities",
        "search_flights",
        "recommend_hotels",
        "discover_places",
        "group_places_by_day",
        "get_weather_forecast",
        "estimate_trip_budget",
    }
    for tool in tools:
        assert len(tool.description) > 60


def test_tools_return_json_errors_instead_of_raising():
    tools = {t.name: t for t in get_langchain_tools()}
    cases = [
        (
            "search_flights",
            {"source": "Atlantis", "destination": "Goa", "travel_date": "2027-02-12"},
        ),
        (
            "search_flights",
            {"source": "Delhi", "destination": "Goa", "travel_date": "someday"},
        ),
        ("recommend_hotels", {"city": "Nowhere"}),
        (
            "estimate_trip_budget",
            {
                "outbound_flight_id": "nope",
                "hotel_id": "nope",
                "num_days": 3,
                "travellers": 1,
            },
        ),
    ]
    for name, args in cases:
        result = json.loads(tools[name].invoke(args))
        assert "error" in result, name


def test_tool_outputs_stay_small_enough_for_a_context_window(next_week, online_weather):
    tools = {t.name: t for t in get_langchain_tools()}
    day = next_week.isoformat()
    outputs = [
        tools["search_flights"].invoke(
            {"source": "Delhi", "destination": "Goa", "travel_date": day}
        ),
        tools["recommend_hotels"].invoke({"city": "Goa"}),
        tools["discover_places"].invoke({"city": "Goa"}),
        tools["group_places_by_day"].invoke({"city": "Goa", "num_days": 7}),
        tools["get_weather_forecast"].invoke(
            {"city": "Goa", "start_date": day, "num_days": 7}
        ),
    ]
    assert all(len(o) < 9000 for o in outputs), [len(o) for o in outputs]

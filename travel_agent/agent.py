"""The LangChain agent.

run_planning_agent() builds a tool-calling agent (LangChain's create_agent, which
runs the ReAct loop on top of LangGraph), streams it so the UI can show live
progress, and returns the agent's final decision as a TripDraft.

parse_trip_request() uses a second, tool-less agent to turn a plain-English
message such as "4 days in Goa from Delhi in March for two, around 60k" into a
structured TripRequest.

Both rely on structured output delivered through a tool call (ToolStrategy),
which every tool-calling provider supports, including those that cannot mix
native JSON-schema output with other tools.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import config
from .data_loader import resolve_city
from .exceptions import IncompleteRequestError, PlanningError, UnknownCityError
from .prompts import parser_prompt, planner_prompt
from .schemas import DayWeather, ParsedRequest, TripDraft, TripRequest
from .tools.langchain_tools import get_langchain_tools
from .utils import parse_date

logger = logging.getLogger(__name__)

ProgressCallback = Optional[Callable[[str], None]]

# Friendly names for the progress messages and the trace.
TOOL_LABELS = {
    "list_supported_cities": "Checking supported cities",
    "search_flights": "Searching flights",
    "recommend_hotels": "Comparing hotels",
    "discover_places": "Looking up attractions",
    "group_places_by_day": "Grouping sights into days",
    "get_weather_forecast": "Checking the weather",
    "estimate_trip_budget": "Estimating the budget",
}


@dataclass
class AgentRun:
    draft: TripDraft
    trace: list[str]
    weather: Optional[list[DayWeather]] = (
        None  # set by fast mode, which fetches it in parallel
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _short(value: object, limit: int = 60) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "..."


def _describe_call(name: str, args: dict) -> str:
    shown = ", ".join(
        f"{k}={_short(v)}" for k, v in args.items() if v not in (None, [], "")
    )
    return (
        f"{TOOL_LABELS.get(name, name)} ({name}: {shown})"
        if shown
        else TOOL_LABELS.get(name, name)
    )


def friendly_error(exc: Exception) -> str:
    """Translate the assorted provider exceptions into one sentence a person can act on."""
    text = f"{type(exc).__name__}: {exc}".lower()
    auth_words = (
        "api key",
        "api_key",
        "authentication",
        "unauthorized",
        "401",
        "permission denied",
        "403",
    )
    if any(w in text for w in auth_words):
        return "The API key was rejected. Check that it is correct and has access to the chosen model."
    if any(
        w in text
        for w in (
            "rate limit",
            "ratelimit",
            "429",
            "quota",
            "insufficient_quota",
            "resource_exhausted",
        )
    ):
        return "The provider's rate limit or quota was reached. Wait a moment or try another provider."
    if any(
        w in text
        for w in (
            "model_not_found",
            "model not found",
            "does not exist",
            "404",
            "not found",
        )
    ):
        return (
            "The provider does not recognise that model name. Change it in the sidebar."
        )
    if "recursion" in text:
        return "The agent took too many steps without finishing."
    if any(w in text for w in ("timeout", "timed out", "connection", "connect")):
        return "The provider could not be reached in time. Check your internet connection and try again."
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def _record_message(message, trace: list[str], progress: ProgressCallback) -> None:
    """Add one new message to the trace and tell the UI about it."""
    if isinstance(message, AIMessage):
        for call in message.tool_calls or []:
            name, args = call.get("name", ""), call.get("args", {}) or {}
            if name == TripDraft.__name__:
                line = "Writing the final itinerary"
            else:
                line = _describe_call(name, args)
            trace.append(line)
            if progress:
                progress(line)
    elif (
        isinstance(message, ToolMessage)
        and message.name
        and message.name != TripDraft.__name__
    ):
        content = str(message.content)
        if '"error"' in content[:12]:
            line = f"{TOOL_LABELS.get(message.name, message.name)} returned an error: {_short(content, 120)}"
            trace.append(line)
            if progress:
                progress(line)


def as_model(value, model_cls):
    if isinstance(value, model_cls):
        return value
    if isinstance(value, dict):
        return model_cls.model_validate(value)
    raise PlanningError("The model did not return a structured result.")


# --------------------------------------------------------------------------
# Planning agent
# --------------------------------------------------------------------------


def build_agent(llm, today: Optional[dt.date] = None):
    """A tool-calling agent that must finish by returning a TripDraft."""
    return create_agent(
        model=llm,
        tools=get_langchain_tools(),
        system_prompt=planner_prompt(today or dt.date.today()),
        response_format=ToolStrategy(TripDraft),
    )


def run_planning_agent(
    request: TripRequest,
    llm,
    progress: ProgressCallback = None,
    today: Optional[dt.date] = None,
) -> AgentRun:
    """Let the agent plan the trip. Raises PlanningError if it fails or returns nothing usable."""
    agent = build_agent(llm, today)
    trace: list[str] = []
    seen = 0
    final_state = None
    if progress:
        progress("Agent started")
    try:
        for state in agent.stream(
            {"messages": [HumanMessage(content=request.to_prompt())]},
            config={"recursion_limit": config.AGENT_RECURSION_LIMIT},
            stream_mode="values",
        ):
            final_state = state
            messages = state.get("messages", [])
            for message in messages[seen:]:
                _record_message(message, trace, progress)
            seen = len(messages)
    except Exception as exc:  # noqa: BLE001 - provider and graph errors all end up here
        logger.warning("Agent run failed: %s", exc, exc_info=True)
        raise PlanningError(friendly_error(exc)) from exc

    structured = (final_state or {}).get("structured_response")
    if structured is None:
        raise PlanningError("The agent finished without producing a plan.")
    try:
        return AgentRun(draft=as_model(structured, TripDraft), trace=trace)
    except ValueError as exc:
        raise PlanningError(f"The agent's plan was malformed: {exc}") from exc


# --------------------------------------------------------------------------
# Plain-English requests
# --------------------------------------------------------------------------


def parse_trip_request(text: str, llm, today: Optional[dt.date] = None) -> TripRequest:
    """Extract a TripRequest from free text. Raises IncompleteRequestError if essentials are missing."""
    today = today or dt.date.today()
    parser = create_agent(
        model=llm,
        tools=[],
        system_prompt=parser_prompt(today),
        response_format=ToolStrategy(ParsedRequest),
    )
    try:
        result = parser.invoke(
            {"messages": [HumanMessage(content=text)]}, config={"recursion_limit": 10}
        )
    except Exception as exc:  # noqa: BLE001
        raise PlanningError(friendly_error(exc)) from exc

    parsed = as_model(result.get("structured_response"), ParsedRequest)

    missing = []
    origin = destination = None
    for label, value in (
        ("origin city", parsed.origin),
        ("destination city", parsed.destination),
    ):
        if not value:
            missing.append(label)
            continue
        try:
            resolved = resolve_city(value).name
        except UnknownCityError as exc:
            raise IncompleteRequestError(str(exc), [label]) from exc
        if label == "origin city":
            origin = resolved
        else:
            destination = resolved

    start = None
    if parsed.start_date:
        try:
            start = parse_date(parsed.start_date)
        except ValueError:
            start = None
    if start is None:
        missing.append("start date")
    elif start < today:
        raise IncompleteRequestError(
            "The start date is in the past. Please give a future date.", ["start date"]
        )

    if missing:
        raise IncompleteRequestError(
            "Please tell me your " + ", ".join(missing) + ".", missing
        )

    days = parsed.num_days or 3
    notes = parsed.notes
    if not config.MIN_TRIP_DAYS <= days <= config.MAX_TRIP_DAYS:
        clamped = min(max(days, config.MIN_TRIP_DAYS), config.MAX_TRIP_DAYS)
        notes = (
            f"{notes} (The traveller asked for {days} days; trips are limited to "
            f"{config.MIN_TRIP_DAYS}-{config.MAX_TRIP_DAYS} days.)".strip()
        )
        days = clamped
    return TripRequest(
        origin=origin,
        destination=destination,
        start_date=start,
        num_days=days,
        travellers=min(max(parsed.travellers or 1, 1), config.MAX_TRAVELLERS),
        budget_inr=parsed.budget_inr or None,
        travel_style=parsed.travel_style or "comfort",
        interests=parsed.interests,
        include_return_flight=parsed.include_return_flight is not False,
        notes=notes,
    )

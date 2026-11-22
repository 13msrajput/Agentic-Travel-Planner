"""The public entry points used by the UI.

    plan_trip(request, engine)       -> TripPlan   (structured request)
    plan_from_text(text, engine)     -> TripPlan   (plain-English request)

Both pick the engine, run it, pass the result through the assembler and return a
verified TripPlan. The engine is one of:

    rule-based   fixed rules, no model, instant, works without a key
    fast         tools run in code, one model call chooses and writes (seconds)
    agent        the model calls the tools itself, step by step (slower)

If a model-based engine fails for any reason (bad key, rate limit, malformed
answer) the rule-based planner takes over and the plan carries a warning.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

from . import config, rule_based
from .agent import friendly_error, parse_trip_request, run_planning_agent
from .assembler import assemble_plan
from .exceptions import LLMConfigurationError, PlanningError, TravelPlannerError
from .fast_planner import run_fast_planner
from .llm import create_chat_model, provider_has_key
from .schemas import TripPlan, TripRequest

logger = logging.getLogger(__name__)

ProgressCallback = Optional[Callable[[str], None]]


@dataclass(frozen=True)
class EngineConfig:
    """Which engine plans the trip, and in which mode."""

    provider: str = config.RULE_BASED
    model: Optional[str] = None
    api_key: Optional[str] = None
    mode: str = config.FAST_MODE

    @property
    def is_rule_based(self) -> bool:
        return self.provider == config.RULE_BASED

    @property
    def is_fast(self) -> bool:
        return self.mode == config.FAST_MODE

    @property
    def label(self) -> str:
        if self.is_rule_based:
            return "Rule-based planner"
        info = config.PROVIDERS[self.provider]
        kind = "AI fast planner" if self.is_fast else "AI agent"
        return f"{kind} ({info.label}, {self.model or config.default_model_for(self.provider)})"


def default_engine() -> EngineConfig:
    """The first AI provider that has an API key in the environment, else the rule-based planner."""
    for provider in config.PROVIDERS:
        if provider_has_key(provider):
            return EngineConfig(provider=provider)
    return EngineConfig()


def _say(progress: ProgressCallback, message: str) -> None:
    if progress:
        progress(message)


def _plan_with_rules(
    request: TripRequest,
    label: str,
    progress: ProgressCallback,
    warnings: Optional[list[str]] = None,
) -> TripPlan:
    _say(progress, "Planning with the rule-based engine")
    draft = rule_based.build_draft(request)
    trace = [
        "Searched flights, hotels and attractions with the rule-based planner",
        "Grouped sights by location and time available",
        "Checked weather and calculated the budget",
    ]
    return assemble_plan(draft, engine=label, trace=trace, warnings=warnings)


def _plan(
    request: TripRequest,
    engine: EngineConfig,
    progress: ProgressCallback,
    allow_fallback: bool,
) -> TripPlan:
    if engine.is_rule_based:
        return _plan_with_rules(request, engine.label, progress)

    try:
        llm = create_chat_model(
            engine.provider, engine.model, engine.api_key, fast=engine.is_fast
        )
        if engine.is_fast:
            run = run_fast_planner(request, llm, progress)
        else:
            run = run_planning_agent(request, llm, progress)
        _say(progress, "Verifying the plan against the datasets")
        return assemble_plan(
            run.draft, engine=engine.label, trace=run.trace, weather_days=run.weather
        )
    except (
        TravelPlannerError,
        ValueError,
    ) as exc:  # ValueError covers pydantic validation errors
        if not allow_fallback:
            raise
        logger.warning("Falling back to the rule-based planner: %s", exc)
        _say(
            progress,
            "The AI planner could not finish, switching to the rule-based planner",
        )
        note = (
            f"The AI planner could not complete this plan ({exc}) "
            "so it was built by the rule-based planner instead."
        )
        return _plan_with_rules(
            request, "Rule-based planner (fallback)", progress, [note]
        )


def plan_trip(
    request: TripRequest,
    engine: EngineConfig,
    progress: ProgressCallback = None,
    allow_fallback: bool = True,
) -> TripPlan:
    """Plan a trip. Raises PlanningError if no engine can produce a valid plan."""
    started = time.perf_counter()
    plan = _plan(request, engine, progress, allow_fallback)
    plan.elapsed_seconds = round(time.perf_counter() - started, 1)
    return plan


def plan_from_text(
    text: str,
    engine: EngineConfig,
    progress: ProgressCallback = None,
    allow_fallback: bool = True,
) -> TripPlan:
    """Plan a trip from a plain-English message. Needs an AI engine to read the message."""
    if engine.is_rule_based:
        raise LLMConfigurationError(
            "Plain-English requests need an AI engine. Pick a provider in the sidebar and add an API "
            "key, or use the guided planner instead."
        )
    started = time.perf_counter()
    llm = create_chat_model(engine.provider, engine.model, engine.api_key, fast=True)
    _say(progress, "Reading your request")
    try:
        request = parse_trip_request(text, llm)
    except PlanningError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PlanningError(friendly_error(exc)) from exc
    plan = plan_trip(request, engine, progress, allow_fallback)
    plan.elapsed_seconds = round(time.perf_counter() - started, 1)
    return plan

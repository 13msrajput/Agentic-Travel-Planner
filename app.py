"""Streamlit front end for the Agentic Travel Planner.

Run with:  streamlit run app.py

This file only handles the page flow: collect the request, run the planner with
live progress, keep the result in session state and hand it to the view
components. The planning itself lives in the travel_agent package.

The model API key is not asked for here. It is read from the environment
(a .env file), so nothing secret ever appears in the browser.
"""

from __future__ import annotations

import datetime as dt
import logging

import streamlit as st
from pydantic import ValidationError

from travel_agent import config
from travel_agent.data_loader import get_dataset, supported_cities
from travel_agent.exceptions import (
    DataError,
    IncompleteRequestError,
    TravelPlannerError,
)
from travel_agent.llm import provider_has_key
from travel_agent.planner import EngineConfig, default_engine, plan_from_text, plan_trip
from travel_agent.schemas import TripRequest
from travel_agent.tools.langchain_tools import get_langchain_tools
from ui import views
from ui.theme import DEFAULT_THEME, THEME_MODES, block, inject_css

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

INTERESTS = [
    "Heritage",
    "Spiritual",
    "Nature",
    "Beaches",
    "Adventure",
    "Culture and museums",
    "Food",
    "Shopping",
    "Nightlife",
    "Scenic views",
    "Wildlife",
]
ENGINE_LABELS = {
    config.RULE_BASED: "Rule-based (no model)",
    **{key: info.label for key, info in config.PROVIDERS.items()},
}
MODE_LABELS = {
    config.FAST_MODE: "Fast (one model call)",
    config.AGENT_MODE: "Autonomous agent (multi-step)",
}
MODE_HELP = {
    config.FAST_MODE: "The tools run in code and the model is called once to choose and write the plan. "
    "Usually a few seconds.",
    config.AGENT_MODE: "The model decides which tool to call and when, step by step. Slower and heavy on "
    "free-tier token limits, but it shows the full tool use.",
}

# One-click examples that fill the form.
PRESETS = [
    {
        "label": "Goa getaway",
        "origin": "Delhi",
        "destination": "Goa",
        "days": 3,
        "travellers": 2,
        "budget": 60000,
        "style": "Comfort",
        "interests": ["Beaches", "Food"],
    },
    {
        "label": "Royal Rajasthan",
        "origin": "Mumbai",
        "destination": "Jaipur",
        "days": 4,
        "travellers": 2,
        "budget": 70000,
        "style": "Comfort",
        "interests": ["Heritage", "Shopping"],
    },
    {
        "label": "Kerala backwaters",
        "origin": "Bengaluru",
        "destination": "Kochi",
        "days": 5,
        "travellers": 2,
        "budget": 55000,
        "style": "Budget",
        "interests": ["Nature", "Food"],
    },
    {
        "label": "Spiritual Varanasi",
        "origin": "Kolkata",
        "destination": "Varanasi",
        "days": 3,
        "travellers": 1,
        "budget": 30000,
        "style": "Budget",
        "interests": ["Spiritual", "Food"],
    },
]

st.set_page_config(
    page_title=f"{views.BRAND_NAME} | {views.BRAND_TAGLINE}",
    layout="wide",
    initial_sidebar_state="auto",
)

# The theme control lives in the sidebar, but its value from this run is already in session state,
# so the stylesheet can be chosen before anything is drawn.
theme_mode = st.session_state.get("theme_mode")
if theme_mode not in THEME_MODES:
    theme_mode = DEFAULT_THEME
inject_css(theme_mode)

try:
    dataset = get_dataset()
except DataError as exc:
    st.error(f"The datasets could not be loaded. {exc}")
    st.stop()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------


def side_title(text: str) -> None:
    block(f'<div class="side-title">{text}</div>')


def engine_status(on: bool, text: str) -> None:
    block(
        f'<div class="status-line"><span class="dot {"on" if on else "off"}"></span>{text}</div>'
    )


def sidebar() -> EngineConfig:
    with st.sidebar:
        views.render_brand()
        side_title("Planning engine")
        options = list(ENGINE_LABELS)
        provider = st.selectbox(
            "Engine",
            options,
            index=options.index(default_engine().provider),
            format_func=ENGINE_LABELS.get,
            label_visibility="collapsed",
            key="engine",
        )
        if provider == config.RULE_BASED:
            engine_status(False, "No model. Fixed rules, instant.")
            engine = EngineConfig()
        else:
            info = config.PROVIDERS[provider]
            if provider_has_key(provider):
                engine_status(True, f"{info.label} key found in your .env")
            else:
                engine_status(
                    False,
                    f"No {info.env_key} found. Add it to your .env file; "
                    "until then the rule-based planner is used.",
                )
            mode = st.radio(
                "Mode", list(MODE_LABELS), format_func=MODE_LABELS.get, key="mode"
            )
            st.caption(MODE_HELP[mode])
            with st.expander("Advanced"):
                model = st.text_input(
                    "Model",
                    value=config.default_model_for(provider),
                    key=f"model_{provider}",
                )
            engine = EngineConfig(
                provider=provider, model=model.strip() or None, mode=mode
            )

        side_title("Appearance")
        st.segmented_control(
            "Theme",
            THEME_MODES,
            default=DEFAULT_THEME,
            key="theme_mode",
            label_visibility="collapsed",
        )
        st.caption("Dark is a soft, low-contrast charcoal.")

        side_title("Data")
        report = dataset.report
        st.caption(
            f"{len(dataset.cities)} cities, {report['flights']['loaded']} flights, "
            f"{report['hotels']['loaded']} hotels and {report['places']['loaded']} attractions. "
            "Fares and rates are indicative samples."
        )
    return engine


# --------------------------------------------------------------------------
# Running the planner
# --------------------------------------------------------------------------


def run_planning(action) -> None:
    """Run `action(progress)` with a live status box and store the outcome in session state."""
    st.session_state.plan = None
    st.session_state.notice = None
    with st.status("Planning your trip", expanded=True) as status:
        try:
            plan = action(status.write)
        except IncompleteRequestError as exc:
            st.session_state.notice = ("warning", str(exc))
            status.update(
                label="A few details are missing", state="error", expanded=False
            )
        except TravelPlannerError as exc:
            st.session_state.notice = ("error", str(exc))
            status.update(label="Planning failed", state="error", expanded=False)
        except Exception:  # noqa: BLE001 - never show a stack trace to the traveller
            logging.getLogger(__name__).exception("Unexpected error while planning")
            st.session_state.notice = (
                "error",
                "Something unexpected went wrong. Please try again.",
            )
            status.update(label="Planning failed", state="error", expanded=False)
        else:
            st.session_state.plan = plan
            status.update(label="Itinerary ready", state="complete", expanded=False)


def apply_preset(preset: dict) -> None:
    """Fill the guided form from an example (runs before the form is drawn)."""
    st.session_state.update(
        {
            "g_origin": preset["origin"],
            "g_destination": preset["destination"],
            "g_start": dt.date.today() + dt.timedelta(days=10),
            "g_days": preset["days"],
            "g_travellers": preset["travellers"],
            "g_budget": preset["budget"],
            "g_style": preset["style"],
            "g_return": True,
            "g_interests": preset["interests"],
            "g_notes": "",
        }
    )


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

engine = sidebar()
views.render_hero()
views.render_trust(
    len(dataset.cities),
    dataset.report["flights"]["loaded"],
    dataset.report["hotels"]["loaded"],
    dataset.report["places"]["loaded"],
    len(get_langchain_tools()),
)
st.session_state.setdefault("plan", None)
st.session_state.setdefault("notice", None)

guided_tab, text_tab = st.tabs(["Guided planner", "Describe your trip"])

with guided_tab:
    cities = supported_cities()
    today = dt.date.today()
    # Defaults live in session state (not in the widgets), so the example buttons can overwrite them cleanly.
    defaults = {
        "g_origin": "Delhi",
        "g_destination": "Goa",
        "g_start": today + dt.timedelta(days=10),
        "g_days": 3,
        "g_travellers": 2,
        "g_budget": 0,
        "g_style": "Comfort",
        "g_return": True,
        "g_interests": [],
        "g_notes": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state["g_start"] < today:  # a page left open overnight
        st.session_state["g_start"] = defaults["g_start"]
    block('<div class="kicker" style="margin:.4rem 0 .5rem">Try an example</div>')
    for column, preset in zip(st.columns(len(PRESETS)), PRESETS):
        column.button(
            preset["label"],
            key=f"preset_{preset['label']}",
            on_click=apply_preset,
            args=(preset,),
            use_container_width=True,
        )

    with st.form("guided_form", border=False):
        c1, c2, c3, c4 = st.columns([1.1, 1.1, 1, 0.8])
        origin = c1.selectbox("From", cities, key="g_origin")
        destination = c2.selectbox("To", cities, key="g_destination")
        start_date = c3.date_input("Start date", min_value=today, key="g_start")
        num_days = c4.number_input(
            "Days",
            min_value=config.MIN_TRIP_DAYS,
            max_value=config.MAX_TRIP_DAYS,
            step=1,
            key="g_days",
        )
        c5, c6, c7, c8 = st.columns([1.1, 1.1, 1, 0.8])
        travellers = c5.number_input(
            "Travellers",
            min_value=1,
            max_value=config.MAX_TRAVELLERS,
            step=1,
            key="g_travellers",
        )
        budget = c6.number_input(
            "Total budget (INR)",
            min_value=0,
            step=5000,
            key="g_budget",
            help="For the whole group. Leave at 0 for no limit.",
        )
        style = c7.selectbox(
            "Travel style", ["Comfort", "Budget", "Luxury"], key="g_style"
        )
        include_return = c8.toggle("Return flight", key="g_return")
        interests = st.pills(
            "Interests", INTERESTS, selection_mode="multi", key="g_interests"
        )
        notes = st.text_input(
            "Anything else we should know?",
            key="g_notes",
            placeholder="For example: prefer morning flights, or travelling with young children",
        )
        submitted = st.form_submit_button("Generate itinerary", type="primary")

    if submitted:
        try:
            request = TripRequest(
                origin=origin,
                destination=destination,
                start_date=start_date,
                num_days=int(num_days),
                travellers=int(travellers),
                budget_inr=int(budget) or None,
                travel_style=style.lower(),
                interests=list(interests or []),
                include_return_flight=include_return,
                notes=notes,
            )
        except ValidationError as exc:
            st.session_state.plan = None
            st.session_state.notice = (
                "error",
                "; ".join(e["msg"] for e in exc.errors()),
            )
        else:
            run_planning(lambda progress: plan_trip(request, engine, progress))

with text_tab:
    with st.form("text_form", border=False):
        message = st.text_area(
            "Describe your trip",
            height=130,
            placeholder="Plan a 4-day trip to Goa from Delhi in the first week of March for two people. "
            "We like beaches and seafood and our budget is around 60,000 rupees.",
        )
        text_submitted = st.form_submit_button(
            "Plan from description", type="primary", disabled=engine.is_rule_based
        )
    if engine.is_rule_based:
        st.caption(
            "Plain-English requests need an AI engine. Choose a provider in the sidebar and add its "
            "API key to your .env file, or use the guided planner."
        )
    if text_submitted:
        if not message.strip():
            st.session_state.plan = None
            st.session_state.notice = (
                "warning",
                "Describe the trip you have in mind first.",
            )
        else:
            run_planning(lambda progress: plan_from_text(message, engine, progress))

notice = st.session_state.notice
if notice:
    getattr(st, notice[0])(notice[1])
if st.session_state.plan is not None:
    views.render_plan(st.session_state.plan)

views.render_footnote()

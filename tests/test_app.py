"""Smoke tests for the Streamlit app, run headlessly with Streamlit's AppTest harness."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from travel_agent import config

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for info in config.PROVIDERS.values():
        monkeypatch.delenv(info.env_key, raising=False)


def fresh_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def submit(at: AppTest, label: str) -> AppTest:
    button = next(b for b in at.button if b.label == label)
    button.click()
    return at.run()


def all_markdown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_app_loads_cleanly_with_the_rule_based_engine_selected():
    at = fresh_app()
    assert not at.exception
    assert at.sidebar.selectbox[0].value == config.RULE_BASED
    assert "Plan the whole trip in one place" in all_markdown(at)
    assert at.session_state["plan"] is None


def test_guided_form_produces_a_full_itinerary(online_weather):
    at = fresh_app()
    at = submit(at, "Generate itinerary")
    assert not at.exception, [e.value for e in at.exception]
    plan = at.session_state["plan"]
    assert plan is not None and plan.origin == "Delhi" and plan.destination == "Goa"
    text = all_markdown(at)
    for expected in ("3-day trip to Goa", "Estimated total", "Rule-based planner"):
        assert expected in text
    assert plan.hotel.name.replace("_", "&#95;") in text or plan.hotel.name in text
    assert len(at.tabs) >= 7  # two input tabs plus five result tabs


def test_budget_and_style_inputs_are_respected(online_weather):
    at = fresh_app()
    budget = next(w for w in at.number_input if w.label == "Total budget (INR)")
    budget.set_value(60000)
    style = next(w for w in at.selectbox if w.label == "Travel style")
    style.set_value("Budget")
    at = submit(at, "Generate itinerary")
    assert not at.exception
    plan = at.session_state["plan"]
    assert plan.budget.budget_limit_inr == 60000 and plan.travel_style == "budget"
    assert plan.budget.within_budget is True


def test_same_city_shows_an_error_and_no_plan():
    at = fresh_app()
    next(w for w in at.selectbox if w.label == "To").set_value("Delhi")
    at = submit(at, "Generate itinerary")
    assert not at.exception
    assert at.session_state["plan"] is None
    assert any("same city" in e.value for e in at.error)


def test_ai_engine_without_a_key_falls_back_and_says_so(online_weather):
    at = fresh_app()
    at.sidebar.selectbox[0].set_value("openai")
    at = at.run()
    assert not at.exception
    at = submit(at, "Generate itinerary")
    assert not at.exception, [e.value for e in at.exception]
    plan = at.session_state["plan"]
    assert plan.engine == "Rule-based planner (fallback)"
    assert any("No API key for OpenAI" in w for w in plan.warnings)


def test_mode_selector_appears_for_ai_engines_and_defaults_to_fast():
    at = fresh_app()
    assert len(at.sidebar.radio) == 0  # nothing to choose with the rule-based engine
    at.sidebar.selectbox[0].set_value("groq")
    at = at.run()
    assert not at.exception
    assert at.sidebar.radio[0].value == config.FAST_MODE


def test_plain_english_form_is_disabled_without_an_ai_engine():
    at = fresh_app()
    button = next(b for b in at.button if b.label == "Plan from description")
    assert button.disabled


# ----------------------------------------------------------------------- redesign: theme, presets, what-if


def stylesheet(at: AppTest) -> str:
    return next(m.value for m in at.markdown if m.value.lstrip().startswith("<style>"))


def test_there_is_no_api_key_field_in_the_sidebar():
    at = fresh_app()
    at.sidebar.selectbox[0].set_value("groq")
    at = at.run()
    assert not at.exception
    labels = [w.label for w in at.sidebar.text_input]
    assert labels == [
        "Model"
    ], labels  # the key comes from the environment, not the browser
    assert not any("key" in (w.label or "").lower() for w in at.sidebar.text_input)


def test_sidebar_shows_whether_a_key_was_found(monkeypatch):
    at = fresh_app()
    at.sidebar.selectbox[0].set_value("groq")
    assert "No GROQ_API_KEY found" in " ".join(
        m.value for m in at.run().sidebar.markdown
    )
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    at = fresh_app()
    at.sidebar.selectbox[0].set_value("groq")
    assert "Groq key found in your .env" in " ".join(
        m.value for m in at.run().sidebar.markdown
    )


def test_dark_is_the_default_theme_and_light_can_be_chosen():
    at = fresh_app()
    css = stylesheet(at)
    assert "--bg:#12151A" in css and "--bg:#F6F5F1" not in css
    at.session_state["theme_mode"] = "Light"
    at = at.run()
    assert not at.exception
    assert "--bg:#F6F5F1" in stylesheet(at) and "--bg:#12151A" not in stylesheet(at)
    at.session_state["theme_mode"] = (
        "Auto"  # a value from an older version falls back to dark
    )
    assert "--bg:#12151A" in stylesheet(at.run())


def test_an_example_button_fills_the_form(online_weather):
    at = fresh_app()
    next(b for b in at.button if b.label == "Royal Rajasthan").click()
    at = at.run()
    assert not at.exception
    assert (
        at.session_state["g_origin"] == "Mumbai"
        and at.session_state["g_destination"] == "Jaipur"
    )
    assert at.session_state["g_days"] == 4 and at.session_state["g_budget"] == 70000
    at = submit(at, "Generate itinerary")
    plan = at.session_state["plan"]
    assert (
        plan.origin,
        plan.destination,
        plan.num_days,
        plan.budget.budget_limit_inr,
    ) == ("Mumbai", "Jaipur", 4, 70000)


def test_result_page_shows_checks_charts_and_every_tab(online_weather):
    at = submit(fresh_app(), "Generate itinerary")
    assert not at.exception, [e.value for e in at.exception]
    text = all_markdown(at)
    for expected in (
        "checks passed",
        "Plan quality checks",
        "Where the money goes",
        "Other options we considered",
        "Temperature range and chance of rain",
        "About the data",
        "Planned in",
    ):
        assert expected in text, expected
    assert 'class="donut"' in text and "weather-chart" in text
    labels = [t.label for t in at.tabs]
    for tab in (
        "Itinerary",
        "Flights and stay",
        "Budget",
        "Weather",
        "Insights",
        "Export",
    ):
        assert tab in labels


def test_changing_the_hotel_recalculates_the_plan(online_weather):
    at = submit(fresh_app(), "Generate itinerary")
    before = at.session_state["plan"]
    from travel_agent import insights

    hotel_box = next(w for w in at.selectbox if w.label == "Hotel")
    hotel_box.set_value(
        insights.alternatives(before, limit=5).hotels[0].ref
    )  # the widget's values are hotel ids
    at = next(b for b in at.button if b.label == "Recalculate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    after = at.session_state["plan"]
    assert after.hotel.hotel_id != before.hotel.hotel_id
    assert after.budget.total_inr != before.budget.total_inr
    assert after.reasoning[-1].startswith("Your change: hotel changed to")

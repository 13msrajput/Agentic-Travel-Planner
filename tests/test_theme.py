"""The theme system: token sets, modes, accessibility of the colour pairs, and the charts."""

import pytest

from travel_agent.schemas import DayPlan, DayWeather
from ui import charts
from ui.theme import (
    DARK,
    DAY_COLOURS,
    DEFAULT_THEME,
    LIGHT,
    THEME_MODES,
    build_css,
    compact,
    esc,
)


def luminance(code: str) -> float:
    channels = [int(code[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_both_themes_define_exactly_the_same_tokens():
    assert set(LIGHT) == set(DARK)


@pytest.mark.parametrize("name,tokens", [("light", LIGHT), ("dark", DARK)])
def test_colour_pairs_are_readable(name, tokens):
    assert contrast(tokens["text"], tokens["bg"]) >= 7, "body text"
    assert contrast(tokens["text"], tokens["surface"]) >= 7, "text on cards"
    assert contrast(tokens["muted"], tokens["bg"]) >= 4.5, "secondary text"
    assert (
        contrast(tokens["muted"], tokens["surface"]) >= 4.5
    ), "secondary text on cards"
    assert (
        contrast(tokens["accent-ink"], tokens["accent"]) >= 4.5
    ), "text on the accent colour"
    assert contrast(tokens["accent"], tokens["surface"]) >= 4.5, "accent used as text"


def test_dark_theme_is_soft_not_black():
    assert DARK["bg"] != "#000000" and DARK["text"] != "#FFFFFF"
    assert luminance(DARK["bg"]) > 0.005  # a charcoal, not pure black
    assert luminance(DARK["text"]) < 0.85  # an off-white, easy on the eyes


def test_two_modes_and_dark_is_the_default():
    assert THEME_MODES == ("Light", "Dark") and DEFAULT_THEME == "Dark"
    light, dark = build_css("Light"), build_css("Dark")
    assert f"--bg:{LIGHT['bg']}" in light and f"--bg:{DARK['bg']}" not in light
    assert f"--bg:{DARK['bg']}" in dark and f"--bg:{LIGHT['bg']}" not in dark
    assert (
        build_css() == dark
        and build_css("Auto") == dark
        and build_css("nonsense") == dark
    )
    assert "prefers-color-scheme" not in light + dark


def test_the_toolbar_is_never_hidden_so_the_sidebar_can_be_reopened():
    css = build_css("Dark")
    # The "open sidebar" button lives inside the toolbar, so only its actions may be hidden.
    assert '[data-testid="stToolbar"],[data-testid="stAppDeployButton"]' not in css
    assert 'stToolbar"]{display:none' not in css.replace(" ", "")
    assert (
        '[data-testid="stToolbarActions"]' in css
        and '[data-testid="stExpandSidebarButton"]' in css
    )


def test_stylesheet_covers_both_widget_generations():
    css = build_css("Light")
    for selector in (
        '[data-testid="stSelectbox"]',
        '[data-testid="stTab"]',
        '[data-baseweb="select"]',
        '[data-baseweb="tab-list"]',
        '[data-testid="stDateInputCalendar"]',
        '[data-testid="stRadioOption"]',
    ):
        assert selector in css, selector


def test_text_helpers():
    assert (
        esc("<b>Hi & *bye*_ `x`") == "&lt;b&gt;Hi &amp; &#42;bye&#42;&#95; &#96;x&#96;"
    )
    assert "\n" not in compact("<div>\n   <p>a\n   b</p>\n</div>") and "a b" in compact(
        "<p>a\n  b</p>"
    )


def test_day_colours_are_distinct():
    assert len(set(DAY_COLOURS)) == len(DAY_COLOURS) >= 7


# ----------------------------------------------------------------------- charts


def day(index, weather):
    import datetime as dt

    return DayPlan(
        day_number=index, date=dt.date(2027, 2, 11 + index), theme="x", weather=weather
    )


def forecast(high, low, rain=10):
    import datetime as dt

    return DayWeather(
        date=dt.date(2027, 2, 12),
        condition="Clear sky",
        temp_max_c=high,
        temp_min_c=low,
        rain_probability_pct=rain,
        source="forecast",
    )


def test_donut_has_one_ring_per_nonzero_part_and_shows_the_total():
    svg = charts.donut(
        [("Flights", 400), ("Hotel", 300), ("Food", 300), ("Tickets", 0)], 1000
    )
    assert svg.count("stroke-dasharray") == 3
    assert "₹1,000" in svg and "Estimated total" in svg


def test_donut_ring_lengths_add_up_to_the_circle():
    import math

    svg = charts.donut([("a", 1), ("b", 1), ("c", 2)], 4)
    lengths = [
        float(x.split()[0])
        for x in __import__("re").findall(r'stroke-dasharray="([^"]+)"', svg)
    ]
    circumference = 2 * math.pi * charts.DONUT_RADIUS
    assert sum(lengths) + len(lengths) * charts.DONUT_GAP == pytest.approx(
        circumference, rel=0.01
    )


def test_weather_chart_draws_every_day():
    days = [
        day(1, forecast(31, 22, 5)),
        day(2, forecast(29, 21, 80)),
        day(3, forecast(33, 24, 0)),
    ]
    svg = charts.weather_chart(days)
    assert (
        svg.startswith("<svg")
        and svg.count('class="range"') == 3
        and svg.count('class="rain"') == 3
    )
    assert "80%" in svg and "31&deg;" in svg


def test_weather_chart_copes_with_missing_data():
    assert charts.weather_chart([day(1, None), day(2, None)]) == ""
    unavailable = DayWeather(
        date=__import__("datetime").date(2027, 2, 12),
        condition="x",
        source="unavailable",
    )
    mixed = charts.weather_chart([day(1, forecast(30, 20)), day(2, unavailable)])
    assert mixed.count('class="range"') == 1 and "no data" in mixed
    by_mm = DayWeather(
        date=__import__("datetime").date(2027, 2, 12),
        condition="Rain",
        temp_max_c=28,
        temp_min_c=22,
        rain_mm=4.0,
        source="forecast",
    )
    assert "40%" in charts.weather_chart([day(1, by_mm)])

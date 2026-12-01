"""The itinerary map: the satellite style, the layers, the 3D view and the tooltips."""

import base64
import datetime as dt
import json
from types import SimpleNamespace

import pytest

from travel_agent.schemas import DayPlan, PlannedActivity
from ui import maps


def activity(name, lat, lon, hours=1.0, fee=0):
    return PlannedActivity(
        place_id=name,
        name=name,
        category="heritage",
        duration_hours=hours,
        entry_fee_inr=fee,
        latitude=lat,
        longitude=lon,
    )


def plan_with(*days):
    return SimpleNamespace(
        days=[
            DayPlan(
                day_number=i,
                date=dt.date(2027, 2, 11 + i),
                theme="x",
                activities=list(acts),
            )
            for i, acts in enumerate(days, start=1)
        ]
    )


GOA = plan_with(
    [
        activity("Basilica", 15.5009, 73.9116),
        activity("Old Goa", 15.5030, 73.9105, 1.5),
    ],
    [activity("Fort Aguada", 15.4925, 73.7736, fee=50)],
    [
        activity("Baga", 15.5551, 73.7517),
        activity("Anjuna", 15.5737, 73.7406),
        activity("Chapora", 15.6065, 73.7360),
    ],
)


def decoded_style(name="Satellite") -> dict:
    url = maps.style_url(name)
    assert url.startswith("data:application/json;base64,")
    return json.loads(base64.b64decode(url.split(",", 1)[1]))


def test_the_satellite_style_stacks_a_dark_base_imagery_and_labels():
    style = decoded_style()
    assert style["version"] == 8
    assert [layer["id"] for layer in style["layers"]] == ["base", "imagery", "labels"]
    assert style["layers"][0]["type"] == "background"
    assert style["sources"]["imagery"]["tiles"] == [maps.IMAGERY_URL]
    assert (
        "Esri" in style["sources"]["imagery"]["attribution"]
    )  # the imagery licence needs this credit
    for source in style["sources"].values():
        assert source["type"] == "raster" and "{z}" in source["tiles"][0]


def test_streets_is_a_plain_style_url():
    assert maps.style_url("Streets") == maps.STREETS_URL and maps.STREETS_URL.endswith(
        "style.json"
    )
    assert set(maps.ATTRIBUTIONS) == set(maps.MAP_STYLES)


def test_the_map_does_not_depend_on_the_theme():
    # One basemap for every theme: nothing in the module takes a theme or colour mode.
    import inspect

    assert "mode" not in inspect.signature(maps.build_deck).parameters
    assert "theme" not in inspect.signature(maps.build_deck).parameters


def test_points_follow_day_and_visiting_order():
    points = maps.collect_points(GOA)
    assert [p["name"] for p in points] == [
        "Basilica",
        "Old Goa",
        "Fort Aguada",
        "Baga",
        "Anjuna",
        "Chapora",
    ]
    assert [p["title"] for p in points][:3] == [
        "Day 1, stop 1",
        "Day 1, stop 2",
        "Day 2, stop 1",
    ]
    assert points[2]["detail"].endswith("₹50 per person") and points[0][
        "detail"
    ].endswith("free entry")
    assert points[0]["color"] == maps.hex_to_rgb(maps.day_colour(1)) and points[3][
        "color"
    ] == maps.hex_to_rgb(maps.day_colour(3))


def test_routes_are_drawn_only_for_days_with_more_than_one_stop():
    deck = maps.build_deck(GOA)
    route_layers = [layer for layer in deck.layers if layer.type == "PathLayer"]
    assert len(route_layers) == 2  # a faint wide line under a bright thin one
    assert len(route_layers[0].data) == 2  # day 2 has one stop, so no route
    assert [len(r["path"]) for r in route_layers[1].data] == [2, 3]


def test_pins_are_pickable_and_carry_tooltip_fields():
    deck = maps.build_deck(GOA)
    pins = [
        layer
        for layer in deck.layers
        if layer.type == "ScatterplotLayer"
        and json.loads(layer.to_json()).get("pickable")
    ]
    assert len(pins) == 1 and len(pins[0].data) == 6
    assert {"title", "name", "detail"} <= set(pins[0].data[0])


def test_3d_tilts_the_camera_and_flat_does_not():
    tilted, flat = maps.build_deck(GOA, tilted=True), maps.build_deck(GOA, tilted=False)
    assert (
        tilted.initial_view_state.pitch == maps.PITCH_3D
        and flat.initial_view_state.pitch == 0
    )
    assert (
        tilted.initial_view_state.zoom < flat.initial_view_state.zoom
    )  # a little wider so nothing is cropped


def test_style_choice_reaches_the_deck():
    assert maps.build_deck(GOA, "Streets").map_style == maps.STREETS_URL
    assert maps.build_deck(GOA, "Satellite").map_style.startswith(
        "data:application/json;base64,"
    )


def test_an_empty_plan_has_no_map():
    assert maps.build_deck(plan_with([], [])) is None


@pytest.mark.parametrize(
    "code,expected",
    [("#2A9D8F", [42, 157, 143]), ("#000000", [0, 0, 0]), ("#FFFFFF", [255, 255, 255])],
)
def test_hex_to_rgb(code, expected):
    assert maps.hex_to_rgb(code) == expected


def test_day_colours_repeat_after_seven_days():
    assert maps.day_colour(1) == maps.day_colour(8)

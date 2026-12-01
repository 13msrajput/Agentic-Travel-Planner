"""The itinerary map.

A satellite hybrid basemap (imagery plus place labels) with the trip drawn on
top: one colour per day, a glowing line along each day's route, and glowing
pins, viewed flat or tilted in 3D. The basemap is the same in the
light and the dark theme on purpose, so the map looks identical either way and
its colours do the work.

How the basemap is delivered
----------------------------
Streamlit draws the map with MapLibre, which loads a "style": a small JSON file
that lists the tile sources and layers. pydeck only accepts a style as a URL, so
the satellite style is built here as a dictionary and handed over as a data URL
(the JSON itself, base64 encoded). No server and no API key are needed.

Imagery is Esri World Imagery and its reference labels, which require the
attribution shown under the map. The "Streets" option is the colourful CARTO
Voyager vector map.
"""

from __future__ import annotations

import base64
import json
from typing import Optional

import pydeck as pdk

from travel_agent.schemas import TripPlan
from travel_agent.utils import format_inr

from .theme import DAY_COLOURS

IMAGERY_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
LABELS_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/"
    "MapServer/tile/{z}/{y}/{x}"
)
STREETS_URL = "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json"

MAP_STYLES = ("Satellite", "Streets")
ATTRIBUTIONS = {
    "Satellite": "Imagery: Esri, Maxar, Earthstar Geographics and the GIS User Community.",
    "Streets": "Map: OpenStreetMap contributors, CARTO.",
}

PITCH_3D = 52  # degrees of tilt in the 3D view


def satellite_style() -> dict:
    """A MapLibre style: a dark base, satellite imagery, then place labels on top."""
    return {
        "version": 8,
        "name": "Atlas satellite",
        "sources": {
            "imagery": {
                "type": "raster",
                "tiles": [IMAGERY_URL],
                "tileSize": 256,
                "maxzoom": 19,
                "attribution": ATTRIBUTIONS["Satellite"],
            },
            "labels": {
                "type": "raster",
                "tiles": [LABELS_URL],
                "tileSize": 256,
                "maxzoom": 19,
            },
        },
        "layers": [
            {
                "id": "base",
                "type": "background",
                "paint": {"background-color": "#0B1220"},
            },
            {"id": "imagery", "type": "raster", "source": "imagery"},
            {"id": "labels", "type": "raster", "source": "labels"},
        ],
    }


def style_url(name: str) -> str:
    """The style to hand to pydeck for a map style name."""
    if name == "Streets":
        return STREETS_URL
    encoded = base64.b64encode(
        json.dumps(satellite_style(), separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    return f"data:application/json;base64,{encoded}"


def hex_to_rgb(code: str) -> list[int]:
    return [int(code[i : i + 2], 16) for i in (1, 3, 5)]


def day_colour(day_number: int) -> str:
    return DAY_COLOURS[(day_number - 1) % len(DAY_COLOURS)]


def collect_points(plan: TripPlan) -> list[dict]:
    """One record per planned stop, in day and visiting order."""
    points = []
    for day in plan.days:
        for order, activity in enumerate(day.activities, start=1):
            fee = (
                "free entry"
                if activity.entry_fee_inr == 0
                else f"{format_inr(activity.entry_fee_inr)} per person"
            )
            points.append(
                {
                    "lon": activity.longitude,
                    "lat": activity.latitude,
                    "color": hex_to_rgb(day_colour(day.day_number)),
                    "title": f"Day {day.day_number}, stop {order}",
                    "name": activity.name,
                    "detail": f"About {activity.duration_hours:g} h, {fee}",
                    "day": day.day_number,
                }
            )
    return points


def build_deck(
    plan: TripPlan, style: str = "Satellite", tilted: bool = True
) -> Optional[pdk.Deck]:
    """The deck for a plan, or None when nothing is scheduled. `tilted` switches the 3D view on or off."""
    points = collect_points(plan)
    if not points:
        return None

    routes = [
        {
            "path": [
                [p["lon"], p["lat"]] for p in points if p["day"] == day.day_number
            ],
            "color": hex_to_rgb(day_colour(day.day_number)),
        }
        for day in plan.days
        if len(day.activities) > 1
    ]
    layers = []
    if routes:
        layers += [  # a wide, faint line under a thin bright one gives the routes their glow
            pdk.Layer(
                "PathLayer",
                data=routes,
                get_path="path",
                get_color="color",
                width_min_pixels=11,
                opacity=0.22,
                cap_rounded=True,
                joint_rounded=True,
            ),
            pdk.Layer(
                "PathLayer",
                data=routes,
                get_path="path",
                get_color="color",
                width_min_pixels=3.5,
                opacity=0.95,
                cap_rounded=True,
                joint_rounded=True,
            ),
        ]
    layers += [
        pdk.Layer(
            "ScatterplotLayer",
            data=points,
            get_position="[lon, lat]",
            get_fill_color="color",
            opacity=0.35,
            get_radius=100,
            radius_min_pixels=14,
            radius_max_pixels=22,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=points,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=[255, 255, 255],
            stroked=True,
            line_width_min_pixels=2,
            get_radius=100,
            radius_min_pixels=8,
            radius_max_pixels=13,
            pickable=True,
        ),
    ]

    view = pdk.data_utils.compute_view(
        [[p["lon"], p["lat"]] for p in points], view_proportion=0.8
    )
    view.pitch = PITCH_3D if tilted else 0
    view.bearing = 0
    if tilted:
        view.zoom = max(view.zoom - 0.3, 1)

    tooltip = {
        "html": (
            "<div style='font-weight:600;margin-bottom:2px'>{title}</div><div>{name}</div>"
            "<div style='opacity:.7;margin-top:2px'>{detail}</div>"
        ),
        "style": {
            "backgroundColor": "rgba(11,18,32,.94)",
            "color": "#E8ECF1",
            "fontFamily": "Inter, sans-serif",
            "fontSize": "12px",
            "padding": "8px 11px",
            "borderRadius": "10px",
            "border": "1px solid rgba(255,255,255,.16)",
        },
    }
    return pdk.Deck(
        layers=layers,
        initial_view_state=view,
        map_style=style_url(style),
        tooltip=tooltip,
    )

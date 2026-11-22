"""Small inline SVG charts.

They are drawn as plain SVG (no charting library) and coloured with the theme's
CSS variables, so they follow the light and dark themes without any extra work.
Each function returns an HTML string; nothing here talks to Streamlit.
"""

from __future__ import annotations

import math

from travel_agent.schemas import DayPlan
from travel_agent.utils import format_inr

DONUT_RADIUS = 62
DONUT_STROKE = 20
DONUT_GAP = 2.2


def donut(
    parts: list[tuple[str, int]],
    centre_value: int,
    centre_label: str = "Estimated total",
) -> str:
    """A ring split into the given (label, amount) parts, coloured with --c1, --c2 ... in order."""
    total = sum(amount for _, amount in parts) or 1
    circumference = 2 * math.pi * DONUT_RADIUS
    rings = [
        f'<circle cx="80" cy="80" r="{DONUT_RADIUS}" fill="none" stroke-width="{DONUT_STROKE}" '
        f'style="stroke:var(--border)"/>'
    ]
    offset = 0.0
    for index, (_, amount) in enumerate(parts, start=1):
        if not amount:
            continue
        length = amount / total * circumference
        dash = max(length - DONUT_GAP, 0.5)
        rings.append(
            f'<circle cx="80" cy="80" r="{DONUT_RADIUS}" fill="none" stroke-width="{DONUT_STROKE}" '
            f'style="stroke:var(--c{index})" stroke-dasharray="{dash:.2f} {circumference - dash:.2f}" '
            f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 80 80)"/>'
        )
        offset += length
    return (
        '<svg class="donut" viewBox="0 0 160 160" width="100%" role="img" '
        'aria-label="Budget split between flights, hotel, food and tickets">'
        + "".join(rings)
        + f'<text x="80" y="82" text-anchor="middle" font-size="17">{format_inr(centre_value)}</text>'
        + f'<text class="sub" x="80" y="98" text-anchor="middle" font-size="8">{centre_label}</text></svg>'
    )


def weather_chart(days: list[DayPlan]) -> str:
    """Daily temperature range (capsules) and chance of rain (bars). Returns '' if there is no weather data."""
    usable = [
        d.weather
        for d in days
        if d.weather
        and d.weather.source != "unavailable"
        and d.weather.temp_max_c is not None
    ]
    if not usable:
        return ""
    low = math.floor(min(w.temp_min_c for w in usable) - 2)
    high = math.ceil(max(w.temp_max_c for w in usable) + 2)
    span = max(high - low, 1)

    # A fixed canvas keeps the text the same size however many days there are.
    count = len(days)
    width, height, pad = 880, 232, 48
    step = (width - 2 * pad) / count
    top, bottom, rain_base, rain_max = 46, 134, 190, 36
    bar_width = min(46.0, step * 0.5)

    def y(temp: float) -> float:
        return bottom - (temp - low) / span * (bottom - top)

    parts = [
        f'<svg class="weather-chart" viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="Daily temperature range and chance of rain">',
        f'<line class="base" x1="{pad}" x2="{width - pad}" y1="{rain_base}" y2="{rain_base}"/>',
    ]
    for index, day in enumerate(days):
        centre = pad + step * (index + 0.5)
        weather = day.weather
        if (
            weather
            and weather.source != "unavailable"
            and weather.temp_max_c is not None
        ):
            top_y, bottom_y = y(weather.temp_max_c), y(weather.temp_min_c)
            parts.append(
                f'<rect class="range" x="{centre - 9:.1f}" y="{top_y:.1f}" width="18" '
                f'height="{max(bottom_y - top_y, 9):.1f}" rx="9"/>'
            )
            parts.append(
                f'<text class="hi" x="{centre:.1f}" y="{top_y - 9:.1f}" text-anchor="middle">'
                f"{weather.temp_max_c:.0f}&deg;</text>"
            )
            parts.append(
                f'<text x="{centre:.1f}" y="{max(bottom_y, top_y + 8) + 16:.1f}" text-anchor="middle">'
                f"{weather.temp_min_c:.0f}&deg;</text>"
            )
            chance = weather.rain_probability_pct
            if chance is None:
                chance = min(100, int((weather.rain_mm or 0) * 10))
            bar = max(chance / 100 * rain_max, 2)
            parts.append(
                f'<rect class="rain" x="{centre - bar_width / 2:.1f}" y="{rain_base - bar:.1f}" '
                f'width="{bar_width:.1f}" height="{bar:.1f}" rx="5"/>'
            )
            parts.append(
                f'<text x="{centre:.1f}" y="{rain_base + 16}" text-anchor="middle">{chance}%</text>'
            )
        else:
            parts.append(
                f'<text x="{centre:.1f}" y="{(top + bottom) / 2:.1f}" text-anchor="middle">no data</text>'
            )
        parts.append(
            f'<text class="hi" x="{centre:.1f}" y="{height - 6}" text-anchor="middle">{day.date:%a %d}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)

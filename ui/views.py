"""View components: each function draws one part of the app or of a finished TripPlan.

They only read from the plan. All planning, pricing and weather logic lives in
travel_agent, so this file is purely about presentation.
"""

from __future__ import annotations

import pydeck as pdk
import streamlit as st

from travel_agent import insights as insight_lib
from travel_agent import refine
from travel_agent.exceptions import TravelPlannerError
from travel_agent.export import plan_to_json, plan_to_markdown
from travel_agent.insights import Alternative, Check, DayMetrics
from travel_agent.schemas import DayPlan, DayWeather, FlightOption, TripPlan
from travel_agent.utils import format_duration, format_inr, short_date_range

from . import charts
from .theme import DAY_COLOURS, block, esc, map_style

BRAND_NAME = "Atlas"
BRAND_TAGLINE = "Agentic travel planner"
TIME_LABELS = {
    "morning": "Morning",
    "afternoon": "Afternoon",
    "evening": "Evening",
    "any": "Flexible",
}

LOGO = '<svg viewBox="0 0 24 24"><path d="M21 3 3 10.4l6.6 2.6L12 20z"/><path d="M9.6 13 21 3"/></svg>'
CHECK_ICONS = {
    "pass": '<svg viewBox="0 0 12 12"><path d="M2.4 6.3 5 8.8l4.6-5.4"/></svg>',
    "note": '<svg viewBox="0 0 12 12"><path d="M6 2.6v4.2M6 9.3v.1"/></svg>',
    "fail": '<svg viewBox="0 0 12 12"><path d="M3 3l6 6M9 3 3 9"/></svg>',
}
CHECK_STATE = {"pass": "Passed", "note": "Review", "fail": "Failed"}
SEP = '<span class="sep"></span>'


def _day_colour(day_number: int) -> str:
    return DAY_COLOURS[(day_number - 1) % len(DAY_COLOURS)]


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


# --------------------------------------------------------------------------
# Page furniture
# --------------------------------------------------------------------------


def render_brand() -> None:
    block(
        f'<div class="brand"><div class="mark">{LOGO}</div><div><div class="name">{esc(BRAND_NAME)}</div>'
        f'<div class="sub">{esc(BRAND_TAGLINE)}</div></div></div>'
    )


def render_hero() -> None:
    chips = "".join(
        f'<span class="pill">{label}</span>'
        for label in (
            "Flights",
            "Hotels",
            "Live weather",
            "Day-wise itinerary",
            "Budget",
        )
    )
    block(f"""
    <div class="hero">
      <div class="kicker">Agentic AI travel planning</div>
      <h1>Plan the whole trip in one place.</h1>
      <p class="lede">Flights, a hotel, the weather and a day-by-day itinerary, put together by an agent
      that checks real tools and data before it answers.</p>
      <div class="pills">{chips}</div>
    </div>
    """)


def render_trust(
    cities: int, flights: int, hotels: int, places: int, tools: int
) -> None:
    items = [
        (cities, "cities"),
        (flights, "flights"),
        (hotels, "hotels"),
        (places, "attractions"),
        (tools, "agent tools"),
    ]
    cells = "".join(
        f"<div><b>{count:,}</b><span>{label}</span></div>" for count, label in items
    )
    block(f'<div class="trust">{cells}</div>')


def render_footnote() -> None:
    block("""
    <div class="footnote">Fares, hotel rates and entry fees are indicative planning estimates built on
    sample data, not live prices. Weather comes from Open-Meteo. Always confirm details with the
    airline, hotel and venue before you book.</div>
    """)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


def _stat(label: str, value: str, sub: str, tone: str = "neutral") -> str:
    return (
        f'<div class="card stat tone-{tone}"><div class="kicker">{esc(label)}</div>'
        f'<div class="value">{esc(value)}</div><div class="sub">{esc(sub)}</div></div>'
    )


def _check_pill(checks: list[Check]) -> str:
    passed, review, failed = insight_lib.summarise_checks(checks)
    if failed:
        return f'<span class="pill bad">{_plural(failed, "check")} failed</span>'
    if review:
        return f'<span class="pill warn">{passed} of {len(checks)} checks passed, {review} to review</span>'
    return f'<span class="pill ok">All {len(checks)} checks passed</span>'


def render_summary(plan: TripPlan, checks: list[Check]) -> None:
    budget = plan.budget
    meta = SEP.join(
        [
            esc(short_date_range(plan.start_date, plan.end_date)),
            esc(_plural(plan.travellers, "traveller")),
            esc(f"{plan.travel_style.title()} style"),
        ]
    )
    took = (
        f'<span class="pill muted">Planned in {max(plan.elapsed_seconds, 0.1):.1f} s</span>'
        if plan.elapsed_seconds is not None
        else ""
    )
    block(f"""
    <div class="result-head">
      <div class="kicker">Your itinerary</div>
      <h2>{esc(plan.title)}</h2>
      <div class="route"><span>{esc(plan.origin)}</span><span class="line"></span>
      <span>{esc(plan.destination)}</span></div>
      <div class="meta">{meta}</div>
      <div class="pills">{_check_pill(checks)}<span class="pill muted">{esc(plan.engine)}</span>{took}</div>
      <p class="lede" style="margin-top:1rem">{esc(plan.summary)}</p>
    </div>
    """)

    if budget.budget_limit_inr is None:
        budget_card = _stat("Budget", "No limit set", "Estimate only")
    elif budget.within_budget:
        budget_card = _stat(
            "Budget",
            f"{format_inr(budget.balance_inr)} under",
            f"Limit {format_inr(budget.budget_limit_inr)}",
            "ok",
        )
    else:
        budget_card = _stat(
            "Budget",
            f"{format_inr(-(budget.balance_inr or 0))} over",
            f"Limit {format_inr(budget.budget_limit_inr)}",
            "bad",
        )
    flights_sub = f"{'Round trip' if plan.return_flight else 'One way'}, {_plural(plan.travellers, 'traveller')}"
    stay_sub = f"{_plural(plan.nights, 'night')}, {_plural(plan.rooms, 'room')}"
    block(
        '<div class="grid four">'
        + _stat(
            "Estimated total",
            format_inr(budget.total_inr),
            f"{format_inr(budget.per_person_inr)} per person",
        )
        + budget_card
        + _stat("Flights", format_inr(budget.flights_inr), flights_sub)
        + _stat("Hotel", format_inr(budget.hotel_inr), stay_sub)
        + "</div>"
    )

    if plan.warnings:
        items = "".join(f"<li>{esc(w)}</li>" for w in plan.warnings)
        block(
            f'<div class="notice"><strong>Worth knowing</strong><ul>{items}</ul></div>'
        )


# --------------------------------------------------------------------------
# Itinerary
# --------------------------------------------------------------------------


def _weather_pills(weather: DayWeather | None) -> str:
    if weather is None or weather.source == "unavailable":
        return '<span class="pill muted">Weather unavailable</span>'
    pills = [f'<span class="pill">{esc(weather.condition)}</span>']
    if weather.temp_max_c is not None and weather.temp_min_c is not None:
        pills.append(
            f'<span class="pill">{weather.temp_max_c:.0f}&deg; / {weather.temp_min_c:.0f}&deg;C</span>'
        )
    if weather.rain_probability_pct is not None:
        pills.append(f'<span class="pill">Rain {weather.rain_probability_pct}%</span>')
    elif weather.rain_mm is not None:
        pills.append(f'<span class="pill">Rain {weather.rain_mm:g} mm</span>')
    if weather.source == "last_year_same_dates":
        pills.append('<span class="pill muted">Last year, same dates</span>')
    return "".join(pills)


def _day_html(day: DayPlan, metric: DayMetrics | None) -> str:
    parts = [
        '<div class="day"><div class="day-head"><div>',
        f'<div class="kicker">Day {day.day_number} {SEP} {day.date:%A %d %b}</div>',
        f"<h3>{esc(day.theme)}</h3></div>",
        f'<div class="weather">{_weather_pills(day.weather)}</div></div>',
    ]
    if day.note:
        parts.append(f'<div class="day-note">{esc(day.note)}</div>')
    if day.weather and day.weather.source != "unavailable" and day.weather.advisory:
        parts.append(f'<div class="advice">{esc(day.weather.advisory)}</div>')
    if not day.activities:
        parts.append(
            '<div class="empty-day">No fixed sights planned for this day.</div>'
        )
    for index, activity in enumerate(day.activities):
        fee = (
            "Free entry"
            if activity.entry_fee_inr == 0
            else f"{format_inr(activity.entry_fee_inr)} per person"
        )
        parts.append(
            f'<div class="stop{" first" if index == 0 else ""}">'
            f'<div class="slot">{TIME_LABELS[activity.time_of_day]}</div>'
            f'<div><div class="stop-name">{esc(activity.name)} '
            f'<span class="pill muted">{esc(activity.category)}</span></div>'
            f'<div class="stop-meta">About {activity.duration_hours:g} h {SEP} {esc(fee)} {SEP} '
            f"Rated {activity.rating}</div>"
            f'<div class="stop-desc">{esc(activity.description)}</div></div></div>'
        )
    if metric and day.activities:
        excursion = (
            '<span class="pill muted">Excursion day</span>' if metric.excursion else ""
        )
        stops = "stop" if metric.stops == 1 else "stops"
        parts.append(
            f'<div class="day-foot"><span><b>{metric.stops}</b> {stops}</span>'
            f"<span><b>{metric.visit_hours:g} h</b> at the sights</span>"
            f"<span><b>{metric.travel_km:.0f} km</b> between stops</span>{excursion}</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _hex_to_rgb(code: str) -> list[int]:
    return [int(code[i : i + 2], 16) for i in (1, 3, 5)]


def render_map(plan: TripPlan, mode: str) -> None:
    """An interactive map: one colour per day, a line along each day's route, tooltips on every stop."""
    points, paths = [], []
    for day in plan.days:
        colour = _hex_to_rgb(_day_colour(day.day_number))
        for order, activity in enumerate(day.activities, start=1):
            points.append(
                {
                    "lon": activity.longitude,
                    "lat": activity.latitude,
                    "color": colour,
                    "title": f"Day {day.day_number}, stop {order}",
                    "name": activity.name,
                }
            )
        if len(day.activities) > 1:
            paths.append(
                {
                    "path": [[a.longitude, a.latitude] for a in day.activities],
                    "color": colour,
                }
            )
    if not points:
        return

    st.markdown("#### Map of planned stops")
    legend = "".join(
        f'<span><span class="dot" style="background:{_day_colour(d.day_number)}"></span>'
        f"Day {d.day_number}</span>"
        for d in plan.days
        if d.activities
    )
    block(f'<div class="legend">{legend}</div>')

    layers = []
    if paths:
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=paths,
                get_path="path",
                get_color="color",
                width_min_pixels=3,
                opacity=0.75,
            )
        )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=points,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=[255, 255, 255],
            stroked=True,
            line_width_min_pixels=2,
            get_radius=120,
            radius_min_pixels=7,
            radius_max_pixels=12,
            pickable=True,
        )
    )
    dark = mode == "Dark"
    tooltip = {
        "html": "<b>{title}</b><br/>{name}",
        "style": {
            "backgroundColor": "#191D23" if dark else "#FFFFFF",
            "color": "#E3E6EA" if dark else "#15181E",
            "fontFamily": "Inter, sans-serif",
            "fontSize": "12px",
            "border": f"1px solid {'#394150' if dark else '#E6E3DB'}",
        },
    }
    view = pdk.data_utils.compute_view(
        [[p["lon"], p["lat"]] for p in points], view_proportion=0.85
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=view,
            map_style=map_style(mode),
            tooltip=tooltip,
        ),
        height=420,
    )


def render_itinerary(plan: TripPlan, metrics: list[DayMetrics], mode: str) -> None:
    for day, metric in zip(plan.days, metrics):
        block(_day_html(day, metric))
    render_map(plan, mode)


# --------------------------------------------------------------------------
# Flights and stay
# --------------------------------------------------------------------------


def _flight_card(label: str, option: FlightOption, day, travellers: int) -> str:
    stops = "Non-stop" if option.stops == 0 else f"1 stop via {option.via}"
    arrival = option.arrival_time + (" +1" if option.arrives_next_day else "")
    layover = (
        f" {SEP} {option.layover_minutes // 60}h {option.layover_minutes % 60:02d}m layover"
        if option.stops
        else ""
    )
    return (
        f'<div class="card"><div class="kicker">{label} {SEP} {day:%a %d %b}</div>'
        f'<div class="route"><span>{esc(option.source)}</span><span class="line"></span>'
        f"<span>{esc(option.destination)}</span></div>"
        f'<div class="bigtime">{option.departure_time} &ndash; {arrival}</div>'
        f'<div class="meta">{esc(option.airline_label)} {SEP} {esc(" + ".join(option.flight_numbers))} {SEP} '
        f"{format_duration(option.total_duration_minutes)} {SEP} {stops}{layover}</div>"
        f'<div class="fare"><strong>{format_inr(option.price_per_person_inr)}</strong> per person {SEP} '
        f"{format_inr(option.price_per_person_inr * travellers)} for {travellers}</div></div>"
    )


def _delta_cell(delta: int) -> str:
    if delta == 0:
        return '<td class="delta">same total</td>'
    kind = "up" if delta > 0 else "down"
    return f'<td class="delta {kind}">{"+" if delta > 0 else "-"}{format_inr(abs(delta))}</td>'


def _alternatives_card(title: str, rows: list[Alternative]) -> str:
    if not rows:
        return ""
    body = "".join(
        f'<tr><td><b>{esc(a.label)}</b><div class="muted" style="font-size:.84rem;margin-top:.15rem">'
        f"{esc(a.detail)}</div></td>{_delta_cell(a.delta_inr)}</tr>"
        for a in rows
    )
    return (
        f'<div class="card"><div class="kicker">{title}</div>'
        f'<table class="ledger"><tbody>{body}</tbody></table></div>'
    )


def _signed(delta: int) -> str:
    return (
        "same total"
        if delta == 0
        else f"{'+' if delta > 0 else '-'}{format_inr(abs(delta))}"
    )


def render_refine(plan: TripPlan, alts: insight_lib.Alternatives) -> None:
    """Swap the hotel or a flight and recalculate instantly. No model call, no network."""
    back_id = plan.return_flight.option_id if plan.return_flight else "none"
    suffix = f"{plan.hotel.hotel_id}_{plan.outbound.option_id}_{back_id}"
    hotels = {plan.hotel.hotel_id: f"{plan.hotel.name} (current)"}
    hotels.update({a.ref: f"{a.label} ({_signed(a.delta_inr)})" for a in alts.hotels})
    outbound = {
        plan.outbound.option_id: f"{plan.outbound.airline_label} "
        f"{' + '.join(plan.outbound.flight_numbers)} (current)"
    }
    outbound.update(
        {
            a.ref: f"{a.label}, {a.detail.split(',')[0]} ({_signed(a.delta_inr)})"
            for a in alts.outbound
        }
    )
    returns = {}
    if plan.return_flight:
        returns = {
            plan.return_flight.option_id: f"{plan.return_flight.airline_label} "
            f"{' + '.join(plan.return_flight.flight_numbers)} (current)"
        }
        returns.update(
            {
                a.ref: f"{a.label}, {a.detail.split(',')[0]} ({_signed(a.delta_inr)})"
                for a in alts.returns
            }
        )

    with st.expander("Change the hotel or flights and recalculate"):
        st.caption(
            "Pick another option and the totals, checks and itinerary notes update instantly. "
            "Nothing is sent to a language model."
        )
        hotel_id = st.selectbox(
            "Hotel", list(hotels), format_func=hotels.get, key=f"refine_hotel_{suffix}"
        )
        left, right = st.columns(2)
        outbound_id = left.selectbox(
            "Outbound flight",
            list(outbound),
            format_func=outbound.get,
            key=f"refine_out_{suffix}",
        )
        return_id = (
            right.selectbox(
                "Return flight",
                list(returns),
                format_func=returns.get,
                key=f"refine_ret_{suffix}",
            )
            if returns
            else None
        )
        if st.button("Recalculate", type="primary", key=f"refine_go_{suffix}"):
            try:
                st.session_state.plan = refine.apply_choices(
                    plan,
                    hotel_id=hotel_id,
                    outbound_id=outbound_id,
                    return_id=return_id,
                )
            except TravelPlannerError as exc:
                st.error(str(exc))
            else:
                st.rerun()


def render_travel(plan: TripPlan) -> None:
    cards = _flight_card("Outbound", plan.outbound, plan.start_date, plan.travellers)
    if plan.return_flight:
        cards += _flight_card(
            "Return", plan.return_flight, plan.end_date, plan.travellers
        )
    block(f'<div class="grid two">{cards}</div>')

    hotel = plan.hotel
    chips = "".join(f'<span class="pill">{esc(a)}</span>' for a in hotel.amenities)
    block(f"""
    <div class="card">
      <div class="kicker">Where you stay</div>
      <div class="route"><span>{esc(hotel.name)}</span></div>
      <div class="meta">{esc(hotel.area)} {SEP} {hotel.stars}-star {SEP} Guest rating {hotel.rating} / 5
      {SEP} {esc(hotel.category.title() if hotel.category else "Hotel")}</div>
      <div class="chips">{chips}</div>
      <div class="fare"><strong>{format_inr(hotel.price_per_night_inr)}</strong> per night {SEP}
      {_plural(plan.nights, "night")} x {_plural(plan.rooms, "room")}
      = <strong>{format_inr(plan.budget.hotel_inr)}</strong></div>
    </div>
    """)

    alts = insight_lib.alternatives(plan, limit=3)
    st.markdown("#### Other options we considered")
    block(
        '<div class="grid three">'
        + _alternatives_card("Hotels", alts.hotels)
        + _alternatives_card("Outbound flights", alts.outbound)
        + _alternatives_card("Return flights", alts.returns)
        + "</div>"
    )
    render_refine(plan, insight_lib.alternatives(plan, limit=5))


# --------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------


def render_budget(plan: TripPlan) -> None:
    budget = plan.budget
    parts = [
        ("Flights", budget.flights_inr),
        ("Hotel", budget.hotel_inr),
        ("Food and local transport", budget.food_and_local_inr),
        ("Attraction tickets", budget.attractions_inr),
    ]
    total = max(budget.total_inr, 1)
    rows = "".join(
        f'<div class="row"><span class="dot" style="background:var(--c{i})"></span>{esc(label)}'
        f"<b>{format_inr(amount)}</b><i>{amount / total:.0%}</i></div>"
        for i, (label, amount) in enumerate(parts, start=1)
    )
    per_day = round(budget.total_inr / max(plan.travellers, 1) / max(plan.num_days, 1))
    block(f"""
    <div class="card"><div class="donut-wrap">
      <div>{charts.donut(parts, budget.total_inr)}</div>
      <div><div class="kicker" style="margin-bottom:.8rem">Where the money goes</div>
        <div class="legend-rows">{rows}</div>
        <div class="meta" style="margin-top:1rem">{format_inr(budget.per_person_inr)} per person
        {SEP} {format_inr(per_day)} per person per day</div></div>
    </div></div>
    """)

    ledger = "".join(
        f"<tr><td>{esc(line.label)}</td><td>{esc(line.detail)}</td>"
        f'<td class="amt">{format_inr(line.amount_inr)}</td></tr>'
        for line in budget.lines
    )
    st.markdown("#### How it is worked out")
    block(f"""
    <div class="card">
      <table class="ledger">
        <thead><tr><th>Item</th><th>Basis</th><th class="amt">Amount</th></tr></thead>
        <tbody>{ledger}
        <tr class="total"><td>Total</td><td>{format_inr(budget.per_person_inr)} per person</td>
        <td class="amt">{format_inr(budget.total_inr)}</td></tr></tbody>
      </table>
    </div>
    """)
    if budget.budget_limit_inr:
        used = budget.total_inr / budget.budget_limit_inr
        st.progress(
            min(used, 1.0),
            text=f"{used:.0%} of your {format_inr(budget.budget_limit_inr)} budget",
        )


# --------------------------------------------------------------------------
# Weather
# --------------------------------------------------------------------------


def render_weather(plan: TripPlan) -> None:
    chart = charts.weather_chart(plan.days)
    if not chart:
        block(
            '<div class="card"><div class="kicker">Weather</div>'
            '<p class="muted" style="margin:.6rem 0 0">No weather data could be fetched for these dates. '
            "Check a live forecast closer to the trip.</p></div>"
        )
        return
    block(f"""
    <div class="card">
      <div class="kicker">Temperature range and chance of rain</div>
      {chart}
      <div class="legend" style="margin:.8rem 0 0"><span><span class="dot" style="background:var(--accent)"></span>
      Daily high and low (&deg;C)</span><span><span class="dot" style="background:var(--c4);opacity:.5"></span>
      Chance of rain</span></div>
    </div>
    """)
    rows = ""
    for day in plan.days:
        w = day.weather
        if w is None or w.source == "unavailable":
            rows += f"<tr><td>{day.date:%a %d %b}</td><td colspan='4' class='muted'>Data unavailable</td></tr>"
            continue
        wind = f"{w.wind_kmh:.0f} km/h" if w.wind_kmh is not None else "-"
        rain = (
            f"{w.rain_probability_pct}%"
            if w.rain_probability_pct is not None
            else f"{w.rain_mm or 0:g} mm"
        )
        rows += (
            f"<tr><td>{day.date:%a %d %b}</td><td>{esc(w.condition)}</td>"
            f"<td>{w.temp_max_c:.0f}&deg; / {w.temp_min_c:.0f}&deg;C</td><td>{rain} {SEP} {wind}</td>"
            f"<td class='muted'>{esc(w.advisory)}</td></tr>"
        )
    sources = {d.weather.source for d in plan.days if d.weather}
    note = (
        "Live forecast from Open-Meteo."
        if sources == {"forecast"}
        else "Some days are beyond the forecast range, so they show last year's weather on the same dates."
    )
    st.markdown("#### Day by day")
    block(f"""
    <div class="card">
      <table class="ledger"><thead><tr><th>Date</th><th>Conditions</th><th>High / low</th><th>Rain and wind</th>
      <th>Advice</th></tr></thead><tbody>{rows}</tbody></table>
      <div class="meta" style="margin-top:.8rem">{note}</div>
    </div>
    """)


# --------------------------------------------------------------------------
# Insights, reasoning and export
# --------------------------------------------------------------------------


def _checks_html(checks: list[Check]) -> str:
    rows = "".join(
        f'<div class="check {c.status}"><div class="badge">{CHECK_ICONS[c.status]}</div>'
        f'<div><div class="title">{esc(c.title)}</div><div class="detail">{esc(c.detail)}</div></div>'
        f'<div class="state">{CHECK_STATE[c.status]}</div></div>'
        for c in checks
    )
    return f'<div class="card"><div class="checks">{rows}</div></div>'


def render_insights(plan: TripPlan, checks: list[Check]) -> None:
    numbers = insight_lib.trip_insights(plan)
    st.markdown("#### Plan quality checks")
    st.caption(
        "These checks re-derive prices, schedules and timings from the datasets. They do not trust "
        "the planner's own numbers."
    )
    block(_checks_html(checks))

    st.markdown("#### Trip insights")
    block(
        '<div class="grid four">'
        + _stat(
            "Sights planned",
            str(numbers.sights),
            f"{numbers.free_sights} free to enter",
        )
        + _stat(
            "Route per day", f"{numbers.avg_travel_km:g} km", "average between stops"
        )
        + _stat(
            "Top-rated sights",
            f"{numbers.top_rated_included} of {numbers.top_rated_total}",
            f"in {plan.destination}'s best-rated five",
        )
        + _stat(
            "Cost per day", format_inr(numbers.per_person_per_day_inr), "per person"
        )
        + "</div>"
    )

    if plan.reasoning:
        st.markdown("#### Why these choices")
        for point in plan.reasoning:
            st.markdown(f"- {point}")
    if plan.tips:
        st.markdown("#### Travel tips")
        for tip in plan.tips:
            st.markdown(f"- {tip}")
    if plan.agent_trace:
        with st.expander(
            f"How the planner worked ({_plural(len(plan.agent_trace), 'step')})"
        ):
            for number, step in enumerate(plan.agent_trace, start=1):
                st.markdown(f"{number}. {step}")

    st.markdown("#### About the data")
    block("""
    <div class="card"><p class="muted" style="margin:0;line-height:1.65">Hotel and attraction names are real;
    ratings, nightly rates and entry fees are indicative sample values. Flight schedules and fares are modelled
    from real airports and airlines, because there is no free source of live fares. Weather is the live
    Open-Meteo forecast for the next 16 days, and last year's actuals beyond that. Every number in the plan is
    read back from these datasets by the assembler, so a language model can choose and explain but cannot
    change a price.</p></div>
    """)


def render_export(plan: TripPlan) -> None:
    stem = f"{plan.destination.lower().replace(' ', '-')}-{plan.start_date.isoformat()}"
    markdown, as_json = plan_to_markdown(plan), plan_to_json(plan)
    left, right, _ = st.columns([1, 1, 2])
    left.download_button(
        "Download itinerary (Markdown)",
        markdown,
        file_name=f"{stem}.md",
        mime="text/markdown",
        on_click="ignore",
        use_container_width=True,
    )
    right.download_button(
        "Download data (JSON)",
        as_json,
        file_name=f"{stem}.json",
        mime="application/json",
        on_click="ignore",
        use_container_width=True,
    )
    with st.expander("Preview the readable itinerary"):
        st.markdown(markdown)
    with st.expander("Preview the JSON"):
        st.code(as_json, language="json")


def render_plan(plan: TripPlan, mode: str = "Light") -> None:
    """The whole result: summary, then one tab per aspect of the trip."""
    checks = insight_lib.verify_plan(plan)
    metrics = insight_lib.day_metrics(plan)
    render_summary(plan, checks)
    itinerary, travel, budget, weather, insights, export = st.tabs(
        ["Itinerary", "Flights and stay", "Budget", "Weather", "Insights", "Export"]
    )
    with itinerary:
        render_itinerary(plan, metrics, mode)
    with travel:
        render_travel(plan)
    with budget:
        render_budget(plan)
    with weather:
        render_weather(plan)
    with insights:
        render_insights(plan, checks)
    with export:
        render_export(plan)

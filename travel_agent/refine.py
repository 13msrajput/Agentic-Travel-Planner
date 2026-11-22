"""What-if changes to a finished plan: swap the hotel or a flight and see the new total.

The change goes through the same assembler as every other plan, so the new
budget is recomputed from the datasets and the checks still apply. Nothing
calls a language model and no network request is made: the weather already
fetched for the plan is reused.
"""

from __future__ import annotations

from typing import Optional

from .assembler import assemble_plan
from .rule_based import day_note
from .schemas import DayDraft, TripDraft, TripPlan
from .tools.flights import get_flight_option
from .tools.hotels import get_hotel


def plan_to_draft(plan: TripPlan) -> TripDraft:
    """The decisions behind a plan, as a draft that can be changed and assembled again."""
    return TripDraft(
        origin=plan.origin,
        destination=plan.destination,
        start_date=plan.start_date.isoformat(),
        num_days=plan.num_days,
        travellers=plan.travellers,
        travel_style=plan.travel_style,
        budget_inr=plan.budget.budget_limit_inr,
        outbound_flight_id=plan.outbound.option_id,
        return_flight_id=plan.return_flight.option_id if plan.return_flight else None,
        hotel_id=plan.hotel.hotel_id,
        days=[
            DayDraft(
                day=d.day_number,
                theme=d.theme,
                place_ids=[a.place_id for a in d.activities],
                note=d.note,
            )
            for d in plan.days
        ],
        summary=plan.summary,
        reasoning=list(plan.reasoning),
        tips=list(plan.tips),
    )


def apply_choices(
    plan: TripPlan,
    *,
    hotel_id: Optional[str] = None,
    outbound_id: Optional[str] = None,
    return_id: Optional[str] = None,
) -> TripPlan:
    """The same trip with a different hotel and/or flights. Raises PlanningError for invalid choices."""
    draft = plan_to_draft(plan)
    changes = []
    days = list(draft.days)

    if hotel_id and hotel_id != plan.hotel.hotel_id:
        draft.hotel_id = hotel_id
        changes.append(f"hotel changed to {get_hotel(hotel_id).name}")
    if outbound_id and outbound_id != plan.outbound.option_id:
        draft.outbound_flight_id = outbound_id
        outbound = get_flight_option(outbound_id)
        days[0] = days[0].model_copy(
            update={
                "note": day_note(1, plan.num_days, [], outbound, plan.return_flight)
            }
        )
        changes.append(
            f"outbound flight changed to {' + '.join(outbound.flight_numbers)}"
        )
    if return_id and plan.return_flight and return_id != plan.return_flight.option_id:
        draft.return_flight_id = return_id
        back = get_flight_option(return_id)
        days[-1] = days[-1].model_copy(
            update={
                "note": day_note(plan.num_days, plan.num_days, [], plan.outbound, back)
            }
        )
        changes.append(f"return flight changed to {' + '.join(back.flight_numbers)}")

    if changes:
        draft.reasoning = draft.reasoning + [
            f"Your change: {'; '.join(changes)}. Totals were recalculated."
        ]
    draft.days = days

    carried = [
        w for w in plan.warnings if w.startswith("The AI planner could not complete")
    ]
    weather = [d.weather for d in plan.days if d.weather is not None]
    trace = plan.agent_trace + (
        [f"Applied your changes and recalculated ({'; '.join(changes)})"]
        if changes
        else []
    )
    updated = assemble_plan(
        draft,
        engine=plan.engine,
        trace=trace,
        warnings=carried,
        weather_days=weather if len(weather) == plan.num_days else None,
    )
    updated.elapsed_seconds = plan.elapsed_seconds
    return updated

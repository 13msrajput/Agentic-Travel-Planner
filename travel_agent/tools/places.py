"""Attraction discovery and day-by-day grouping.

Two jobs live here:

* search_places       - rank a city's attractions by rating and the traveller's interests.
* group_places_by_day - choose which sights to visit each day so that every day is
  geographically compact and fits the time available.

How the grouping works
----------------------
Each sight is worth something (its rating, plus a bonus for matching the
traveller's interests) and costs something (it spreads the day out). The planner:

1. keeps the best-ranked sights as candidates;
2. builds a first plan greedily, adding each sight to the day where it adds the
   least spread;
3. improves the plan with a small local search: move a sight to another day,
   drop it, or swap two sights, whenever that lowers the total cost;
4. never lets a day exceed its time budget. Arrival and departure days are
   shorter, and far-away sights (excursions) count their road time too, with
   several sights in the same far-off area sharing one trip.
"""

from __future__ import annotations

import math
import re
from typing import Optional

from .. import config
from ..data_loader import CATEGORY_SYNONYMS, get_dataset, resolve_city
from ..exceptions import PlanningError
from ..schemas import City, Place
from ..utils import clean_text, haversine_km

SLOT_ORDER = {"morning": 0, "afternoon": 1, "any": 1, "evening": 2}


# --------------------------------------------------------------------------
# Interests and scoring
# --------------------------------------------------------------------------


def interest_categories(interests: Optional[list[str]]) -> set[str]:
    """Turn free-text interests ('Beaches', 'Food & markets') into our category names."""
    wanted: set[str] = set()
    for item in interests or []:
        key = clean_text(item)
        for category, words in CATEGORY_SYNONYMS.items():
            if category in key or any(
                re.search(rf"\b{re.escape(w)}", key) for w in words
            ):
                wanted.add(category)
    return wanted


def place_score(place: Place, wanted: set[str]) -> float:
    """Rating, with a bonus when the category matches what the traveller likes."""
    return place.rating + (1.0 if place.category in wanted else 0.0)


def get_place(place_id: str) -> Place:
    place = get_dataset().places_by_id.get(str(place_id).strip())
    if place is None:
        raise PlanningError(f"Place '{place_id}' is not in the dataset.")
    return place


def distance_from_centre_km(place: Place, city: City) -> float:
    return haversine_km(city.latitude, city.longitude, place.latitude, place.longitude)


def search_places(
    city: str,
    interests: Optional[list[str]] = None,
    min_rating: float = 0.0,
    max_entry_fee: Optional[int] = None,
    limit: int = 12,
) -> list[Place]:
    """A city's attractions, best matches first."""
    city_obj = resolve_city(city)
    wanted = interest_categories(interests)
    places = get_dataset().places_by_city.get(city_obj.name, [])
    places = [
        p
        for p in places
        if p.rating >= min_rating
        and (max_entry_fee is None or p.entry_fee_inr <= max_entry_fee)
    ]
    return sorted(places, key=lambda p: (-place_score(p, wanted), p.name))[:limit]


# --------------------------------------------------------------------------
# Time budgeting
# --------------------------------------------------------------------------


def extra_travel_hours(place: Place, city: City) -> float:
    """Round-trip road time for sights outside the city's core."""
    km = distance_from_centre_km(place, city)
    return max(0.0, km - config.NEARBY_RADIUS_KM) * 2 / config.EXCURSION_SPEED_KMH


def local_hours(place: Place) -> float:
    return place.avg_visit_hours + config.LOCAL_HOP_HOURS


def cluster_hours(places: list[Place], city: City) -> float:
    """Time needed for a set of sights in one day.

    Visit times add up. Excursion travel does not, because sights in the same
    far-off area share one trip, so only the longest leg counts.
    """
    if not places:
        return 0.0
    return sum(local_hours(p) for p in places) + max(
        extra_travel_hours(p, city) for p in places
    )


def day_capacities(
    num_days: int, first_day_hours: float, last_day_hours: float, hours_per_day: float
) -> list[float]:
    capacities = [hours_per_day] * num_days
    capacities[0] = min(first_day_hours, hours_per_day)
    if num_days > 1:
        capacities[-1] = min(last_day_hours, hours_per_day)
    return capacities


# --------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------

# How much a rating point above 3.0 is worth, expressed as kilometres of extra
# spread within a day. Bigger numbers make the planner pack more sights in.
VALUE_KM_PER_POINT = 12.0
MAX_IMPROVEMENT_PASSES = 3  # per sight, so the search always terminates quickly


def order_within_day(places: list[Place]) -> list[Place]:
    """Morning sights first, evening last, nearest-neighbour order inside each slot."""
    ordered: list[Place] = []
    last: Optional[Place] = None
    for slot in (0, 1, 2):
        group = [p for p in places if SLOT_ORDER[p.best_time] == slot]
        while group:
            nxt = (
                group[0]
                if last is None
                else min(
                    group,
                    key=lambda p: haversine_km(
                        last.latitude, last.longitude, p.latitude, p.longitude
                    ),
                )
            )
            ordered.append(nxt)
            group.remove(nxt)
            last = nxt
    return ordered


def _flat_xy(place: Place, city: City) -> tuple[float, float]:
    """Kilometres east and north of the city centre. A flat map is accurate enough within ~100 km."""
    east = (
        (place.longitude - city.longitude)
        * 111.32
        * math.cos(math.radians(city.latitude))
    )
    north = (place.latitude - city.latitude) * 110.57
    return east, north


def _optimise_days(
    pool: list[Place], capacities: list[float], city: City, wanted: set[str]
) -> list[list[Place]]:
    """Assign sights to days, minimising (spread - value) without breaking any day's time budget."""
    by_id = {p.place_id: p for p in pool}
    local = {p.place_id: local_hours(p) for p in pool}
    extra = {p.place_id: extra_travel_hours(p, city) for p in pool}
    value = {
        p.place_id: VALUE_KM_PER_POINT * (place_score(p, wanted) - 3.0) for p in pool
    }
    xy = {p.place_id: _flat_xy(p, city) for p in pool}
    longest_days_first = sorted(range(len(capacities)), key=lambda d: -capacities[d])

    def day_cost(ids: list[str], capacity: float) -> Optional[float]:
        """Spread minus value for one day, or None if the day would overrun."""
        if not ids:
            return 0.0
        if sum(local[i] for i in ids) + max(extra[i] for i in ids) > capacity + 1e-9:
            return None
        cx = sum(xy[i][0] for i in ids) / len(ids)
        cy = sum(xy[i][1] for i in ids) / len(ids)
        spread = sum(math.hypot(xy[i][0] - cx, xy[i][1] - cy) for i in ids)
        return spread - sum(value[i] for i in ids)

    def solve(order: list[Place]) -> tuple[list[list[str]], float]:
        days: list[list[str]] = [[] for _ in capacities]
        costs = [0.0] * len(capacities)

        # First plan: each sight goes to the day where it adds the least cost.
        # Longer days are tried first, so ties go to them and excursions get a full day.
        for place in order:
            best: Optional[tuple[float, int, float]] = None
            for d in longest_days_first:
                new = day_cost(days[d] + [place.place_id], capacities[d])
                if new is not None and (best is None or new - costs[d] < best[0]):
                    best = (new - costs[d], d, new)
            if best and best[0] < 0:
                days[best[1]].append(place.place_id)
                costs[best[1]] = best[2]

        def try_change(changes: dict[int, list[str]]) -> bool:
            """Apply new contents for the given days if all are feasible and the total cost drops."""
            new_costs = {}
            for d, ids in changes.items():
                cost = day_cost(ids, capacities[d])
                if cost is None:
                    return False
                new_costs[d] = cost
            if sum(new_costs.values()) < sum(costs[d] for d in changes) - 1e-9:
                for d, ids in changes.items():
                    days[d], costs[d] = ids, new_costs[d]
                return True
            return False

        def one_improvement() -> bool:
            assigned = {i: d for d, ids in enumerate(days) for i in ids}
            free = [i for i in by_id if i not in assigned]

            # Move a sight to another day, or drop it.
            for i, d in assigned.items():
                without = [x for x in days[d] if x != i]
                if try_change({d: without}):
                    return True
                for e in range(len(days)):
                    if e != d and try_change({d: without, e: days[e] + [i]}):
                        return True

            # Bring in an unplaced sight, or swap it for one already planned.
            for i in free:
                for e in range(len(days)):
                    if try_change({e: days[e] + [i]}):
                        return True
                    for j in days[e]:
                        if try_change({e: [x for x in days[e] if x != j] + [i]}):
                            return True

            # Swap two sights planned on different days.
            for a in range(len(days)):
                for b in range(a + 1, len(days)):
                    for i in days[a]:
                        for j in days[b]:
                            if try_change(
                                {
                                    a: [x for x in days[a] if x != i] + [j],
                                    b: [x for x in days[b] if x != j] + [i],
                                }
                            ):
                                return True
            return False

        for _ in range(MAX_IMPROVEMENT_PASSES * len(pool)):
            if not one_improvement():
                break
        return days, sum(costs)

    # Local search can get stuck, so try three different starting orders and keep the best plan:
    # by rating, excursions first (they need a whole day), and the city core first.
    starts = [
        pool,
        sorted(pool, key=lambda p: -extra[p.place_id]),
        sorted(pool, key=lambda p: extra[p.place_id]),
    ]
    best_days, _ = min((solve(order) for order in starts), key=lambda result: result[1])
    return [[by_id[i] for i in ids] for ids in best_days]


def group_places_by_day(
    city: str,
    num_days: int,
    interests: Optional[list[str]] = None,
    first_day_hours: float = config.FIRST_DAY_HOURS,
    last_day_hours: float = config.LAST_DAY_HOURS,
    hours_per_day: float = config.SIGHTSEEING_HOURS_PER_DAY,
    exclude_ids: Optional[set[str]] = None,
) -> list[list[Place]]:
    """One list of attractions per day, in visiting order.

    Days can come back empty, for example a day that is mostly spent travelling.
    """
    city_obj = resolve_city(city)
    wanted = interest_categories(interests)
    excluded = exclude_ids or set()
    candidates = [
        p
        for p in get_dataset().places_by_city.get(city_obj.name, [])
        if p.place_id not in excluded
    ]
    if not candidates:
        raise PlanningError(f"No attractions are available for {city_obj.name}.")

    capacities = day_capacities(
        num_days, first_day_hours, last_day_hours, hours_per_day
    )
    ranked = sorted(candidates, key=lambda p: (-place_score(p, wanted), p.name))

    # Candidates: the best sights, with enough surplus for the optimiser to choose from.
    pool, filled = [], 0.0
    for place in ranked:
        if filled >= sum(capacities) * 1.6:
            break
        pool.append(place)
        filled += local_hours(place)

    days = _optimise_days(pool, capacities, city_obj, wanted)
    return [order_within_day(day) for day in days]


# --------------------------------------------------------------------------
# Tool-friendly output
# --------------------------------------------------------------------------


def _describe(place: Place, city: City, with_description: bool = True) -> dict:
    entry = {
        "place_id": place.place_id,
        "name": place.name,
        "category": place.category,
        "rating": place.rating,
        "visit_hours": place.avg_visit_hours,
        "entry_fee_inr": place.entry_fee_inr,
        "best_time": place.best_time,
        "distance_from_centre_km": round(distance_from_centre_km(place, city), 1),
    }
    if (
        with_description
    ):  # long text costs tokens, so the day-group output leaves it out
        entry["description"] = place.description
    return entry


def find_places(
    city: str,
    interests: Optional[list[str]] = None,
    min_rating: float = 0.0,
    max_entry_fee: Optional[int] = None,
    limit: int = 12,
) -> dict:
    city_obj = resolve_city(city)
    places = search_places(city, interests, min_rating, max_entry_fee, limit)
    result = {
        "city": city_obj.name,
        "best_season": city_obj.best_season,
        "places": [_describe(p, city_obj) for p in places],
    }
    if not places:
        result["note"] = "No attractions match these filters."
    return result


def find_day_groups(
    city: str,
    num_days: int,
    interests: Optional[list[str]] = None,
    first_day_hours: float = config.FIRST_DAY_HOURS,
    last_day_hours: float = config.LAST_DAY_HOURS,
) -> dict:
    city_obj = resolve_city(city)
    groups = group_places_by_day(
        city, num_days, interests, first_day_hours, last_day_hours
    )
    return {
        "city": city_obj.name,
        "note": (
            "Each day is a geographically compact set of sights that fits in the time "
            "available. Day 1 and the last day are shorter because of travel."
        ),
        "days": [
            {
                "day": index,
                "approx_hours": round(cluster_hours(places, city_obj), 1),
                "places": [
                    _describe(p, city_obj, with_description=False) for p in places
                ],
            }
            for index, places in enumerate(groups, start=1)
        ],
    }

"""Hotel search and ranking.

"Best value" rewards a high guest rating and penalises price, but with
diminishing returns on price. A well-rated mid-range hotel therefore beats an
expensive one that is only slightly better.
"""

from __future__ import annotations

from typing import Literal, Optional

from ..data_loader import get_dataset, resolve_city
from ..exceptions import PlanningError
from ..schemas import Hotel

SortBy = Literal["best_value", "cheapest", "rating", "stars"]


def value_score(hotel: Hotel) -> float:
    """Higher is better. Rating above 3.0 counts as quality; price is in thousands of rupees."""
    quality = max(hotel.rating - 3.0, 0.1)
    return (quality**1.5) * 100 / ((hotel.price_per_night_inr / 1000) ** 0.6)


_SORT_KEYS = {
    "best_value": lambda h: (-value_score(h), h.price_per_night_inr),
    "cheapest": lambda h: (h.price_per_night_inr, -h.rating),
    "rating": lambda h: (-h.rating, h.price_per_night_inr),
    "stars": lambda h: (-h.stars, -h.rating, h.price_per_night_inr),
}


def search_hotels(
    city: str,
    min_stars: Optional[int] = None,
    max_stars: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_price_per_night: Optional[int] = None,
    amenities: Optional[list[str]] = None,
    sort_by: SortBy = "best_value",
    limit: int = 5,
) -> list[Hotel]:
    """Hotels in a city that pass the filters, best first."""
    city_name = resolve_city(city).name
    if sort_by not in _SORT_KEYS:
        raise PlanningError(f"sort_by must be one of {sorted(_SORT_KEYS)}.")
    hotels = get_dataset().hotels_by_city.get(city_name, [])

    wanted = [a.strip().lower() for a in (amenities or []) if a.strip()]

    def passes(hotel: Hotel) -> bool:
        if min_stars and hotel.stars < min_stars:
            return False
        if max_stars and hotel.stars > max_stars:
            return False
        if min_rating and hotel.rating < min_rating:
            return False
        if max_price_per_night and hotel.price_per_night_inr > max_price_per_night:
            return False
        have = [a.lower() for a in hotel.amenities]
        return all(any(w in item for item in have) for w in wanted)

    return sorted((h for h in hotels if passes(h)), key=_SORT_KEYS[sort_by])[:limit]


def get_hotel(hotel_id: str) -> Hotel:
    hotel = get_dataset().hotels_by_id.get(str(hotel_id).strip())
    if hotel is None:
        raise PlanningError(f"Hotel '{hotel_id}' is not in the dataset.")
    return hotel


def find_hotels(
    city: str,
    min_stars: Optional[int] = None,
    max_stars: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_price_per_night: Optional[int] = None,
    amenities: Optional[list[str]] = None,
    sort_by: SortBy = "best_value",
    limit: int = 5,
    nights: Optional[int] = None,
    rooms: int = 1,
) -> dict:
    """Search result as a plain dict, shaped for the language model to read."""
    hotels = search_hotels(
        city,
        min_stars,
        max_stars,
        min_rating,
        max_price_per_night,
        amenities,
        sort_by,
        limit,
    )
    result = {
        "city": resolve_city(city).name,
        "price_basis": "INR per night for one standard double room, indicative, before taxes",
        "hotels": [],
    }
    for hotel in hotels:
        entry = {
            "hotel_id": hotel.hotel_id,
            "name": hotel.name,
            "area": hotel.area,
            "stars": hotel.stars,
            "guest_rating": hotel.rating,
            "price_per_night_inr": hotel.price_per_night_inr,
            "category": hotel.category,
            "amenities": hotel.amenities,
        }
        if nights:
            entry["stay_cost_inr"] = hotel.price_per_night_inr * nights * max(rooms, 1)
        result["hotels"].append(entry)
    if not hotels:
        result["note"] = (
            "No hotels match these filters. Relax the star, rating or price limits."
        )
    return result

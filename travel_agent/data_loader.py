"""Load and normalise the JSON datasets.

The bundled files already use the canonical field names. The loader is also
forgiving about files that do not: it maps common alternatives ("from" / "to",
"price" / "fare", "type" / "category" ...) onto the canonical schema, so you can
drop your own flights.json, hotels.json or places.json into ./data without
touching any code. Rows that cannot be repaired are skipped and counted, and
the counts are available in Dataset.report for the UI to show.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from . import config
from .exceptions import DataError, UnknownCityError
from .schemas import City, Flight, Hotel, Place
from .utils import clean_text, haversine_km, minutes_to_clock, time_to_minutes, to_int

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Accepted alternative field names (all compared in lower case with underscores)
# --------------------------------------------------------------------------

FLIGHT_FIELDS = {
    "flight_id": ["flight_id", "id"],
    "airline": ["airline", "airline_name", "carrier"],
    "flight_number": ["flight_number", "flight_no", "flight", "number"],
    "source": [
        "source",
        "from",
        "origin",
        "source_city",
        "departure_city",
        "from_city",
    ],
    "destination": [
        "destination",
        "to",
        "dest",
        "destination_city",
        "arrival_city",
        "to_city",
    ],
    "departure_time": ["departure_time", "dep_time", "departure", "depart_time"],
    "arrival_time": ["arrival_time", "arr_time", "arrival"],
    "duration": [
        "duration_minutes",
        "duration_mins",
        "duration_min",
        "duration",
        "duration_hours",
    ],
    "price": ["price_inr", "price", "fare", "cost", "base_price", "total_fare"],
    "stops": ["stops", "total_stops", "num_stops"],
    "operating_days": ["operating_days", "days", "days_of_operation"],
}
HOTEL_FIELDS = {
    "hotel_id": ["hotel_id", "id"],
    "name": ["name", "hotel_name", "hotel"],
    "city": ["city", "location", "destination"],
    "area": ["area", "locality", "neighbourhood", "neighborhood", "address"],
    "stars": ["stars", "star_rating", "star", "category_stars", "class"],
    "rating": ["rating", "guest_rating", "review_score", "user_rating"],
    "price": [
        "price_per_night_inr",
        "price_per_night",
        "price",
        "rate",
        "tariff",
        "cost_per_night",
    ],
    "category": ["category", "type", "hotel_type"],
    "amenities": ["amenities", "facilities", "features"],
}
PLACE_FIELDS = {
    "place_id": ["place_id", "id"],
    "name": ["name", "place", "place_name", "attraction"],
    "city": ["city", "location", "destination"],
    "category": ["category", "type", "kind", "tag"],
    "rating": ["rating", "google_review_rating", "review_score", "user_rating"],
    "hours": [
        "avg_visit_hours",
        "time_needed",
        "time_needed_to_visit",
        "visit_hours",
        "duration_hours",
        "duration",
    ],
    "fee": [
        "entry_fee_inr",
        "entry_fee",
        "entrance_fee",
        "ticket_price",
        "fee",
        "price",
    ],
    "latitude": ["latitude", "lat"],
    "longitude": ["longitude", "lon", "lng", "long"],
    "best_time": ["best_time", "best_time_of_day", "time_of_day"],
    "description": ["description", "about", "summary", "significance"],
}

# Plain-English words that map onto our eleven categories.
CATEGORY_SYNONYMS = {
    "heritage": [
        "heritage",
        "historical",
        "history",
        "fort",
        "palace",
        "monument",
        "ruins",
        "architecture",
        "tomb",
    ],
    "spiritual": [
        "spiritual",
        "religious",
        "temple",
        "church",
        "mosque",
        "gurudwara",
        "shrine",
        "pilgrimage",
        "worship",
    ],
    "nature": [
        "nature",
        "park",
        "garden",
        "botanical",
        "waterfall",
        "hill",
        "valley",
        "lake",
        "forest",
        "trekking",
    ],
    "beach": ["beach", "beaches", "coast", "seaside"],
    "adventure": [
        "adventure",
        "sports",
        "water sports",
        "theme park",
        "amusement",
        "trek",
        "safari",
        "rafting",
    ],
    "culture": [
        "culture",
        "cultural",
        "museum",
        "art",
        "gallery",
        "arts",
        "show",
        "performance",
    ],
    "food": [
        "food",
        "foodie",
        "street food",
        "cuisine",
        "culinary",
        "restaurant",
        "cafe",
    ],
    "shopping": ["shopping", "market", "bazaar", "mall", "souvenir", "handicraft"],
    "nightlife": ["nightlife", "club", "bar", "pub", "party", "night"],
    "scenic": [
        "scenic",
        "viewpoint",
        "views",
        "sunset",
        "sunrise",
        "promenade",
        "boat",
        "cruise",
    ],
    "wildlife": ["wildlife", "zoo", "sanctuary", "national park", "animals", "birds"],
}
CATEGORIES = tuple(CATEGORY_SYNONYMS)

_PART_OF_DAY = {
    "early_morning": "05:30",
    "morning": "09:00",
    "afternoon": "14:00",
    "evening": "18:30",
    "night": "21:30",
    "late_night": "23:30",
}


# --------------------------------------------------------------------------
# Small parsing helpers
# --------------------------------------------------------------------------


def _pick(record: dict, names: list[str], default: Any = None) -> Any:
    """First non-empty value among the accepted field names."""
    lowered = {str(k).strip().lower().replace(" ", "_"): v for k, v in record.items()}
    for name in names:
        value = lowered.get(name)
        if value not in (None, ""):
            return value
    return default


def _pick_with_key(record: dict, names: list[str]) -> tuple[Any, str]:
    lowered = {str(k).strip().lower().replace(" ", "_"): v for k, v in record.items()}
    for name in names:
        value = lowered.get(name)
        if value not in (None, ""):
            return value, name
    return None, ""


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else default


def _parse_clock(value: Any) -> Optional[str]:
    """Accept '14:05', '2:05 PM', ISO date-times and words like 'Evening'."""
    if value in (None, ""):
        return None
    text = str(value).strip()
    key = text.lower().replace(" ", "_").replace("-", "_")
    if key in _PART_OF_DAY:
        return _PART_OF_DAY[key]
    try:
        return minutes_to_clock(time_to_minutes(text))
    except ValueError:
        match = re.search(r"(\d{1,2}:\d{2})", text)
        return minutes_to_clock(time_to_minutes(match.group(1))) if match else None


def _parse_duration_minutes(value: Any, key: str = "") -> Optional[int]:
    """Accept 150, 2.5 (hours), '2h 30m', '02:30' and '150 min'."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)) or re.fullmatch(
        r"\d+(\.\d+)?", str(value).strip()
    ):
        number = float(value)
        if "min" in key:
            return int(round(number))
        if "hour" in key or number <= 24:
            return int(round(number * 60))
        return int(round(number))
    text = str(value).lower()
    hours = re.search(r"(\d+(?:\.\d+)?)\s*h", text)
    mins = re.search(r"(\d+)\s*m", text)
    if hours or mins:
        return int(
            round(
                (float(hours.group(1)) * 60 if hours else 0)
                + (int(mins.group(1)) if mins else 0)
            )
        )
    clock = re.fullmatch(r"(\d{1,2}):(\d{2})", text.strip())
    if clock:
        return int(clock.group(1)) * 60 + int(clock.group(2))
    return None


def _parse_stops(value: Any) -> int:
    if value in (None, ""):
        return 0
    text = str(value).strip().lower()
    if text in {"non-stop", "nonstop", "non stop", "direct", "zero", "0"}:
        return 0
    if text in {"one", "1 stop", "1"}:
        return 1
    digits = re.search(r"\d+", text)
    return int(digits.group()) if digits else 1


def _parse_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [part.strip() for part in re.split(r"[;,|]", str(value)) if part.strip()]


def canonical_category(text: Any) -> str:
    """Map a free-text category ('Historical', 'Temple', 'Water Sports') onto one of our eleven."""
    key = clean_text(text or "")
    if key in CATEGORY_SYNONYMS:
        return key
    for category, words in CATEGORY_SYNONYMS.items():
        if any(word in key for word in words):
            return category
    return "culture"


def _parse_best_time(value: Any) -> str:
    text = clean_text(value or "")
    for slot in ("morning", "afternoon", "evening"):
        if slot in text:
            return slot
    return "any"


# --------------------------------------------------------------------------
# Record normalisers (return None for rows that cannot be repaired)
# --------------------------------------------------------------------------


def _normalise_city(raw: dict) -> City:
    return City(
        name=str(raw["name"]).strip(),
        state=str(raw.get("state", "")),
        airport_code=str(raw.get("airport_code", "")).upper(),
        airport_name=str(raw.get("airport_name", "")),
        latitude=float(raw["latitude"]),
        longitude=float(raw["longitude"]),
        best_season=str(raw.get("best_season", "")),
        aliases=[str(a) for a in raw.get("aliases", [])],
    )


def _normalise_flight(raw: dict, index: int, resolve) -> Optional[Flight]:
    source, destination = _pick(raw, FLIGHT_FIELDS["source"]), _pick(
        raw, FLIGHT_FIELDS["destination"]
    )
    airline = _pick(raw, FLIGHT_FIELDS["airline"])
    price = to_int(_pick(raw, FLIGHT_FIELDS["price"]))
    if not (source and destination and airline and price > 0):
        return None
    src, dst = resolve(source), resolve(destination)
    if src is None or dst is None or src.name == dst.name:
        return None

    departure = _parse_clock(_pick(raw, FLIGHT_FIELDS["departure_time"]))
    duration_raw, duration_key = _pick_with_key(raw, FLIGHT_FIELDS["duration"])
    duration = _parse_duration_minutes(duration_raw, duration_key)
    arrival = _parse_clock(_pick(raw, FLIGHT_FIELDS["arrival_time"]))
    if departure is None:
        return None
    if duration is None and arrival is not None:
        duration = (time_to_minutes(arrival) - time_to_minutes(departure)) % (24 * 60)
    if duration is None or duration <= 0:
        # Fall back to a distance-based estimate so the row is still usable.
        km = haversine_km(src.latitude, src.longitude, dst.latitude, dst.longitude)
        duration = int(round(35 + km / 760 * 60))
    if arrival is None:
        arrival = minutes_to_clock(time_to_minutes(departure) + duration)

    code = re.sub(r"[^A-Za-z0-9]", "", str(airline))[:2].upper()
    number = str(_pick(raw, FLIGHT_FIELDS["flight_number"], f"{index:04d}")).strip()
    flight_number = number if re.search(r"[A-Za-z]", number) else f"{code} {number}"
    flight_id = str(
        _pick(raw, FLIGHT_FIELDS["flight_id"], re.sub(r"\s+", "", flight_number))
    )

    days = _pick(raw, FLIGHT_FIELDS["operating_days"])
    operating = (
        [int(d) for d in days if str(d).isdigit() and 0 <= int(d) <= 6]
        if isinstance(days, list)
        else []
    )
    return Flight(
        flight_id=flight_id,
        airline=str(airline).strip(),
        airline_code=code,
        flight_number=flight_number,
        source=src.name,
        source_code=src.airport_code,
        destination=dst.name,
        destination_code=dst.airport_code,
        departure_time=departure,
        arrival_time=arrival,
        duration_minutes=int(duration),
        distance_km=int(
            round(
                haversine_km(src.latitude, src.longitude, dst.latitude, dst.longitude)
            )
        ),
        price_inr=price,
        stops=_parse_stops(_pick(raw, FLIGHT_FIELDS["stops"])),
        operating_days=operating or list(range(7)),
    )


def _normalise_hotel(raw: dict, index: int, resolve) -> Optional[Hotel]:
    name = _pick(raw, HOTEL_FIELDS["name"])
    city = resolve(_pick(raw, HOTEL_FIELDS["city"], ""))
    price = to_int(_pick(raw, HOTEL_FIELDS["price"]))
    if not (name and city and price > 0):
        return None
    rating = _to_float(_pick(raw, HOTEL_FIELDS["rating"]), 4.0)
    if rating > 5:  # some files use a 10-point scale
        rating = rating / 2
    stars = to_int(_pick(raw, HOTEL_FIELDS["stars"]), 0)
    if not 1 <= stars <= 5:
        stars = (
            5 if price >= 9000 else 4 if price >= 5000 else 3 if price >= 2500 else 2
        )
    return Hotel(
        hotel_id=str(
            _pick(raw, HOTEL_FIELDS["hotel_id"], f"H-{city.airport_code}-{index:03d}")
        ),
        name=str(name).strip(),
        city=city.name,
        area=str(_pick(raw, HOTEL_FIELDS["area"], "")),
        stars=stars,
        rating=round(min(max(rating, 1.0), 5.0), 1),
        price_per_night_inr=price,
        category=str(_pick(raw, HOTEL_FIELDS["category"], "")).lower(),
        amenities=_parse_list(_pick(raw, HOTEL_FIELDS["amenities"])),
    )


def _normalise_place(raw: dict, index: int, resolve) -> Optional[Place]:
    name = _pick(raw, PLACE_FIELDS["name"])
    city = resolve(_pick(raw, PLACE_FIELDS["city"], ""))
    if not (name and city):
        return None
    lat, lon = _pick(raw, PLACE_FIELDS["latitude"]), _pick(
        raw, PLACE_FIELDS["longitude"]
    )
    latitude = _to_float(lat, city.latitude) if lat not in (None, "") else city.latitude
    longitude = (
        _to_float(lon, city.longitude) if lon not in (None, "") else city.longitude
    )
    rating = _to_float(_pick(raw, PLACE_FIELDS["rating"]), 4.0)
    if rating > 5:
        rating = rating / 2
    hours = _to_float(_pick(raw, PLACE_FIELDS["hours"]), 1.5)
    return Place(
        place_id=str(
            _pick(raw, PLACE_FIELDS["place_id"], f"P-{city.airport_code}-{index:03d}")
        ),
        name=str(name).strip(),
        city=city.name,
        category=canonical_category(_pick(raw, PLACE_FIELDS["category"], "")),
        rating=round(min(max(rating, 1.0), 5.0), 1),
        avg_visit_hours=min(max(hours, 0.25), 8.0),
        entry_fee_inr=to_int(_pick(raw, PLACE_FIELDS["fee"]), 0),
        latitude=latitude,
        longitude=longitude,
        best_time=_parse_best_time(_pick(raw, PLACE_FIELDS["best_time"])),
        description=str(_pick(raw, PLACE_FIELDS["description"], "")).strip(),
    )


# --------------------------------------------------------------------------
# Dataset container
# --------------------------------------------------------------------------


@dataclass
class Dataset:
    cities: dict[str, City]
    flights: list[Flight]
    hotels: list[Hotel]
    places: list[Place]
    aliases: dict[str, str] = field(
        default_factory=dict
    )  # lower-case alias -> city name
    flights_by_route: dict[tuple[str, str], list[Flight]] = field(default_factory=dict)
    flights_by_id: dict[str, Flight] = field(default_factory=dict)
    hotels_by_id: dict[str, Hotel] = field(default_factory=dict)
    places_by_id: dict[str, Place] = field(default_factory=dict)
    hotels_by_city: dict[str, list[Hotel]] = field(default_factory=dict)
    places_by_city: dict[str, list[Place]] = field(default_factory=dict)
    report: dict[str, dict[str, int]] = field(default_factory=dict)


def _record_id(record: Flight | Hotel | Place) -> str:
    """The id field of whichever kind of record this is."""
    return (
        getattr(record, "flight_id", None)
        or getattr(record, "hotel_id", None)
        or record.place_id
    )


def _read_json_list(path: Path) -> list[dict]:
    if not path.exists():
        raise DataError(
            f"Dataset file not found: {path}. Run 'python scripts/build_datasets.py' to create it."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"Could not read {path.name}: {exc}") from exc
    if isinstance(data, dict):  # e.g. {"flights": [...]}
        lists = [v for v in data.values() if isinstance(v, list)]
        data = lists[0] if len(lists) == 1 else []
    if not isinstance(data, list) or not data:
        raise DataError(f"{path.name} does not contain a list of records.")
    return [r for r in data if isinstance(r, dict)]


def _build_alias_map(cities: dict[str, City]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for city in cities.values():
        for label in [city.name, city.airport_code, *city.aliases]:
            if label:
                aliases[clean_text(label)] = city.name
    return aliases


def _lookup_city(
    name: Any, cities: dict[str, City], aliases: dict[str, str]
) -> Optional[City]:
    """Match a user- or file-supplied city name. Returns None when nothing matches."""
    key = clean_text(str(name or "").split(",")[0])
    if not key:
        return None
    if key in aliases:
        return cities[aliases[key]]
    close = difflib.get_close_matches(key, list(aliases), n=1, cutoff=0.82)
    return cities[aliases[close[0]]] if close else None


@lru_cache(maxsize=1)
def get_dataset() -> Dataset:
    """Load every file once and index it. Cached for the life of the process."""
    data_dir = config.DATA_DIR
    cities = {}
    for raw in _read_json_list(data_dir / "cities.json"):
        try:
            city = _normalise_city(raw)
            cities[city.name] = city
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("Skipping a city record: %s", exc)
    if not cities:
        raise DataError("cities.json has no usable records.")
    aliases = _build_alias_map(cities)

    def resolve(name: Any) -> Optional[City]:
        return _lookup_city(name, cities, aliases)

    report: dict[str, dict[str, int]] = {}

    def load(filename: str, normaliser) -> list:
        rows = _read_json_list(data_dir / filename)
        records, seen = [], set()
        for index, raw in enumerate(rows, start=1):
            try:
                record = normaliser(raw, index, resolve)
            except (ValueError, TypeError, KeyError) as exc:
                logger.debug("Row %d of %s rejected: %s", index, filename, exc)
                record = None
            if record is None:
                continue
            identifier = _record_id(record)
            if identifier in seen:  # keep ids unique
                continue
            seen.add(identifier)
            records.append(record)
        report[filename.replace(".json", "")] = {
            "loaded": len(records),
            "skipped": len(rows) - len(records),
        }
        if not records:
            raise DataError(f"{filename} has no usable records after normalisation.")
        return records

    flights = load("flights.json", _normalise_flight)
    hotels = load("hotels.json", _normalise_hotel)
    places = load("places.json", _normalise_place)

    dataset = Dataset(
        cities=cities,
        flights=flights,
        hotels=hotels,
        places=places,
        aliases=aliases,
        report=report,
    )
    for flight in flights:
        dataset.flights_by_route.setdefault(
            (flight.source, flight.destination), []
        ).append(flight)
        dataset.flights_by_id[flight.flight_id] = flight
    for hotel in hotels:
        dataset.hotels_by_id[hotel.hotel_id] = hotel
        dataset.hotels_by_city.setdefault(hotel.city, []).append(hotel)
    for place in places:
        dataset.places_by_id[place.place_id] = place
        dataset.places_by_city.setdefault(place.city, []).append(place)
    return dataset


def reload_dataset() -> Dataset:
    """Drop the cache and load again (used by tests and after swapping data files)."""
    get_dataset.cache_clear()
    return get_dataset()


def resolve_city(name: str) -> City:
    """Find a city by name, alias, airport code or a close misspelling."""
    dataset = get_dataset()
    city = _lookup_city(name, dataset.cities, dataset.aliases)
    if city is None:
        supported = ", ".join(sorted(dataset.cities))
        raise UnknownCityError(
            f"'{name}' is not covered by the datasets. Supported cities: {supported}."
        )
    return city


def supported_cities() -> list[str]:
    return sorted(get_dataset().cities)

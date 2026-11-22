"""Build the JSON datasets in ./data from the curated seed files.

Run from the project root:

    python scripts/build_datasets.py

What is built
-------------
cities.json   City reference data (coordinates, airport, best season, aliases).
hotels.json   Real, well-known hotels with indicative ratings and nightly rates.
places.json   Real attractions with coordinates, visit durations and entry fees.
flights.json  A representative domestic flight schedule.

A note on the flight data
-------------------------
There is no free, static source for real airline fares, so flights.json is
generated. The ingredients are real (airports, coordinates, carriers that serve
each airport, and a hub-and-spoke route network) while the schedule, flight
numbers and fares are modelled:

    * distance is the great-circle distance between the two airports;
    * block time = 35 minutes of taxi and climb + cruise at ~760 km/h;
    * fare = base fare + per-km rate, scaled by carrier positioning, the time of
      day (early and late flights are cheaper, peak slots dearer) and a small
      random spread.

The random generator is seeded, so the output is identical on every run. If you
have a real flight file, drop it into ./data/flights.json instead: the loader in
travel_agent/data_loader.py accepts common alternative field names.
"""

from __future__ import annotations

import json
import math
import random
from itertools import combinations
from pathlib import Path

from seeds.cities_seed import CITIES
from seeds.hotels_seed import HOTELS
from seeds.places_seed import PLACES

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RNG_SEED = 20261106

# --------------------------------------------------------------------------
# Flight model
# --------------------------------------------------------------------------

# code -> (airline name, fare multiplier, market weight)
AIRLINES = {
    "6E": ("IndiGo", 1.00, 5.0),
    "AI": ("Air India", 1.18, 3.0),
    "QP": ("Akasa Air", 0.97, 1.6),
    "IX": ("Air India Express", 0.95, 1.6),
    "SG": ("SpiceJet", 0.92, 1.0),
}

# Airports each carrier is assumed to serve. IndiGo and Air India fly everywhere.
ALL_AIRPORTS = {c["airport_code"] for c in CITIES}
AIRLINE_AIRPORTS = {
    "6E": ALL_AIRPORTS,
    "AI": ALL_AIRPORTS,
    "QP": {"DEL", "BOM", "BLR", "HYD", "AMD", "GOI", "COK", "CCU", "VNS"},
    "IX": {"DEL", "BOM", "BLR", "HYD", "MAA", "CCU", "GOI", "JAI", "COK", "AMD", "VNS"},
    "SG": {
        "DEL",
        "BOM",
        "BLR",
        "HYD",
        "MAA",
        "CCU",
        "GOI",
        "JAI",
        "AMD",
        "COK",
        "VNS",
        "SXR",
    },
}

# Flight numbers are drawn from a plausible range for each carrier.
NUMBER_RANGES = {
    "6E": (200, 6999),
    "AI": (401, 999),
    "QP": (1100, 1999),
    "IX": (1000, 1999),
    "SG": (100, 999),
}

# Route network: all metro pairs fly directly, smaller airports connect to a
# chosen set of metros. Everything else is reached through a connection.
HUBS = ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU"]
SPOKE_LINKS = {
    "AMD": ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU", "GOI", "JAI", "COK"],
    "GOI": ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU", "AMD", "JAI", "COK"],
    "JAI": ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU", "AMD", "GOI"],
    "COK": ["DEL", "BOM", "BLR", "HYD", "MAA", "CCU", "AMD", "GOI"],
    "UDR": ["DEL", "BOM", "HYD", "BLR"],
    "VNS": ["DEL", "BOM", "BLR", "HYD", "CCU"],
    "ATQ": ["DEL", "BOM", "BLR", "CCU"],
    "SXR": ["DEL", "BOM", "BLR", "HYD", "CCU"],
}
BUSY_SPOKES = {"AMD", "GOI", "JAI", "COK"}

# Departure slots in minutes after midnight (05:45 ... 22:25).
DEPARTURE_SLOTS = [345, 400, 455, 545, 625, 735, 840, 930, 1020, 1110, 1185, 1260, 1345]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def clock(minutes: int) -> str:
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def route_pairs() -> list[tuple[str, str]]:
    """All unordered airport pairs that get direct flights."""
    pairs = {frozenset(p) for p in combinations(HUBS, 2)}
    for spoke, partners in SPOKE_LINKS.items():
        pairs.update(frozenset((spoke, other)) for other in partners)
    return sorted(tuple(sorted(p)) for p in pairs)


def flights_per_direction(a: str, b: str) -> int:
    """How many daily departures to generate for one direction of a pair."""
    if a in HUBS and b in HUBS:
        return 9
    if a in HUBS or b in HUBS:
        spoke = b if a in HUBS else a
        return 5 if spoke in BUSY_SPOKES else 3
    return 2


def time_of_day_factor(dep_minutes: int) -> float:
    """Early and late departures are cheaper; the morning and evening peaks dearer."""
    if dep_minutes < 390:
        return 0.92
    if dep_minutes < 600:
        return 1.08
    if dep_minutes < 960:
        return 0.97
    if dep_minutes < 1260:
        return 1.10
    return 0.93


def build_flights() -> list[dict]:
    rng = random.Random(RNG_SEED)
    airports = {c["airport_code"]: c for c in CITIES}
    used_numbers: set[tuple[str, int]] = set()
    flights: list[dict] = []

    for a, b in route_pairs():
        km = haversine_km(
            airports[a]["airport_lat"],
            airports[a]["airport_lon"],
            airports[b]["airport_lat"],
            airports[b]["airport_lon"],
        )
        for src, dst in ((a, b), (b, a)):
            count = flights_per_direction(a, b)
            eligible = [
                code
                for code in AIRLINES
                if src in AIRLINE_AIRPORTS[code] and dst in AIRLINE_AIRPORTS[code]
            ]
            weights = [AIRLINES[code][2] for code in eligible]

            # IndiGo always flies the route; the remaining flights are shared out by market weight.
            carriers = ["6E"] + rng.choices(eligible, weights=weights, k=count - 1)
            slots = sorted(rng.sample(DEPARTURE_SLOTS, count))

            for carrier, slot in zip(carriers, slots):
                name, multiplier, _ = AIRLINES[carrier]
                low, high = NUMBER_RANGES[carrier]
                number = rng.randint(low, high)
                while (carrier, number) in used_numbers:
                    number = rng.randint(low, high)
                used_numbers.add((carrier, number))

                dep = int(round((slot + rng.randint(-20, 20)) / 5) * 5)
                block = 35 + km / 760 * 60
                duration = int(round((block + rng.choice([-5, 0, 0, 5, 10])) / 5) * 5)

                base = 1900 + 2.6 * km
                price = (
                    base
                    * multiplier
                    * time_of_day_factor(dep)
                    * rng.uniform(0.94, 1.06)
                )
                price = int(round(price / 10) * 10)

                if rng.random() < 0.88:
                    days = list(range(7))
                else:
                    days = sorted(rng.sample(range(7), rng.choice([4, 5, 6])))

                flights.append(
                    {
                        "flight_id": f"{carrier}{number}",
                        "airline": name,
                        "airline_code": carrier,
                        "flight_number": f"{carrier} {number}",
                        "source": airports[src]["name"],
                        "source_code": src,
                        "destination": airports[dst]["name"],
                        "destination_code": dst,
                        "departure_time": clock(dep),
                        "arrival_time": clock(dep + duration),
                        "duration_minutes": duration,
                        "distance_km": int(round(km)),
                        "price_inr": price,
                        "stops": 0,
                        "operating_days": days,
                    }
                )

    flights.sort(
        key=lambda f: (f["source_code"], f["destination_code"], f["departure_time"])
    )
    return flights


# --------------------------------------------------------------------------
# Hotels, places and cities
# --------------------------------------------------------------------------


def build_hotels() -> list[dict]:
    codes = {c["name"]: c["airport_code"] for c in CITIES}
    records = []
    for city, rows in HOTELS.items():
        for i, (name, area, stars, rating, price, category, amenities) in enumerate(
            rows, start=1
        ):
            records.append(
                {
                    "hotel_id": f"H-{codes[city]}-{i:02d}",
                    "name": name,
                    "city": city,
                    "area": area,
                    "stars": stars,
                    "rating": rating,
                    "price_per_night_inr": price,
                    "category": category,
                    "amenities": amenities,
                }
            )
    return records


def build_places() -> list[dict]:
    codes = {c["name"]: c["airport_code"] for c in CITIES}
    records = []
    for city, rows in PLACES.items():
        for i, (
            name,
            category,
            rating,
            hours,
            fee,
            lat,
            lon,
            best_time,
            description,
        ) in enumerate(rows, start=1):
            records.append(
                {
                    "place_id": f"P-{codes[city]}-{i:02d}",
                    "name": name,
                    "city": city,
                    "category": category,
                    "rating": rating,
                    "avg_visit_hours": hours,
                    "entry_fee_inr": fee,
                    "latitude": lat,
                    "longitude": lon,
                    "best_time": best_time,
                    "description": description,
                }
            )
    return records


def build_cities() -> list[dict]:
    return [dict(c) for c in CITIES]


# --------------------------------------------------------------------------
# Output and sanity checks
# --------------------------------------------------------------------------


def write_json(path: Path, records: list[dict]) -> None:
    """One record per line: compact, diff-friendly and still easy to read."""
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    path.write_text("[\n  " + ",\n  ".join(lines) + "\n]\n", encoding="utf-8")


def check(cities, flights, hotels, places) -> None:
    names = {c["name"] for c in cities}
    assert {h["city"] for h in hotels} == names, "every city needs hotels"
    assert {p["city"] for p in places} == names, "every city needs places"
    for p in places:
        assert (
            6 < p["latitude"] < 37 and 68 < p["longitude"] < 98
        ), f"bad coordinates: {p['name']}"
        assert 0 < p["avg_visit_hours"] <= 8, f"bad duration: {p['name']}"
    for h in hotels:
        assert (
            1 <= h["stars"] <= 5
            and 3 <= h["rating"] <= 5
            and h["price_per_night_inr"] > 0
        ), h["name"]
    for f in flights:
        assert 40 <= f["duration_minutes"] <= 360, f["flight_id"]
        assert (
            1500 <= f["price_inr"] <= 20000
        ), f"{f['flight_id']} price {f['price_inr']}"
    ids = [f["flight_id"] for f in flights]
    assert len(ids) == len(set(ids)), "flight ids must be unique"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    cities, flights = build_cities(), build_flights()
    hotels, places = build_hotels(), build_places()
    check(cities, flights, hotels, places)

    write_json(DATA_DIR / "cities.json", cities)
    write_json(DATA_DIR / "flights.json", flights)
    write_json(DATA_DIR / "hotels.json", hotels)
    write_json(DATA_DIR / "places.json", places)

    print(f"cities.json   {len(cities):>4} records")
    print(
        f"flights.json  {len(flights):>4} records across {len(route_pairs())} airport pairs"
    )
    print(f"hotels.json   {len(hotels):>4} records")
    print(f"places.json   {len(places):>4} records")


if __name__ == "__main__":
    main()

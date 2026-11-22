"""The loader copes with differently named fields, so a different set of JSON files can be dropped in."""

import json

import pytest

from travel_agent import config
from travel_agent.data_loader import get_dataset, reload_dataset
from travel_agent.exceptions import DataError


@pytest.fixture
def custom_data(tmp_path, monkeypatch):
    """A tiny data folder whose files use other field names than the bundled ones."""
    cities = [
        {
            "name": "Delhi",
            "airport_code": "DEL",
            "latitude": 28.61,
            "longitude": 77.21,
            "aliases": [],
        },
        {
            "name": "Goa",
            "airport_code": "GOI",
            "latitude": 15.49,
            "longitude": 73.82,
            "aliases": [],
        },
    ]
    flights = [
        {
            "airline": "IndiGo",
            "from": "Delhi",
            "to": "Goa",
            "dep_time": "Evening",
            "duration": "2h 30m",
            "fare": "₹4,800",
            "total_stops": "non-stop",
        },
        {
            "carrier": "Air India",
            "source_city": "Delhi",
            "destination_city": "Goa",
            "departure": "2:15 PM",
            "duration_hours": 2.75,
            "price": 6100,
        },
        {
            "airline": "Broken",
            "from": "Delhi",
            "to": "Atlantis",
            "price": 1000,
        },  # unknown city: skipped
        {
            "airline": "NoPrice",
            "from": "Delhi",
            "to": "Goa",
            "dep_time": "10:00",
        },  # no price: skipped
    ]
    hotels = [
        {
            "hotel_name": "Sea View Resort",
            "location": "Goa",
            "price_per_night": 3200,
            "star_rating": "4 Star",
            "review_score": 8.4,
            "facilities": "pool, wifi",
        },
    ]
    places = [
        {
            "place": "Baga Beach",
            "city": "Goa",
            "type": "Beach",
            "google_review_rating": 4.4,
            "time_needed": 2,
            "entrance_fee": 0,
            "best_time_of_day": "Evening",
        },
        {
            "attraction": "Old Fort",
            "location": "Delhi",
            "type": "Historical",
            "rating": 4.1,
            "lat": 28.65,
            "lng": 77.24,
        },
    ]
    for name, rows in (
        ("cities", cities),
        ("flights", flights),
        ("hotels", hotels),
        ("places", places),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    yield tmp_path
    monkeypatch.undo()
    reload_dataset()


def test_alternative_field_names_are_understood(custom_data):
    ds = reload_dataset()
    assert ds.report["flights"] == {"loaded": 2, "skipped": 2}
    first, second = ds.flights
    assert (first.airline, first.source, first.destination) == (
        "IndiGo",
        "Delhi",
        "Goa",
    )
    assert (
        first.price_inr == 4800
        and first.duration_minutes == 150
        and first.departure_time == "18:30"
    )
    assert first.stops == 0
    assert (
        second.departure_time == "14:15"
        and second.duration_minutes == 165
        and second.arrival_time == "17:00"
    )

    hotel = ds.hotels[0]
    assert (
        hotel.stars == 4 and hotel.rating == 4.2
    )  # 8.4 out of 10 becomes 4.2 out of 5
    assert hotel.amenities == ["pool", "wifi"]

    beach = next(p for p in ds.places if p.name == "Baga Beach")
    assert (
        beach.category == "beach"
        and beach.best_time == "evening"
        and beach.avg_visit_hours == 2
    )
    fort = next(p for p in ds.places if p.name == "Old Fort")
    assert fort.category == "heritage" and fort.latitude == 28.65


def test_missing_file_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    get_dataset.cache_clear()
    with pytest.raises(DataError) as error:
        get_dataset()
    assert "build_datasets.py" in str(error.value)
    monkeypatch.undo()
    reload_dataset()

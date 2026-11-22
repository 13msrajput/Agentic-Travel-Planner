"""The bundled datasets are complete and internally consistent."""

from travel_agent.data_loader import canonical_category, get_dataset, resolve_city
from travel_agent.exceptions import UnknownCityError
import pytest


def test_all_files_load_without_skipping_rows():
    ds = get_dataset()
    assert len(ds.cities) == 14
    for name, counts in ds.report.items():
        assert counts["skipped"] == 0, f"{name} had rows that could not be loaded"
    assert len(ds.flights) > 500 and len(ds.hotels) > 100 and len(ds.places) > 150


def test_every_city_has_hotels_places_and_flights():
    ds = get_dataset()
    for city in ds.cities:
        assert ds.hotels_by_city.get(city), f"no hotels in {city}"
        assert len(ds.places_by_city.get(city, [])) >= 9, f"too few places in {city}"
        assert any(
            city in route for route in ds.flights_by_route
        ), f"no flights touch {city}"


def test_every_city_has_a_budget_option_and_a_luxury_option():
    ds = get_dataset()
    for city, hotels in ds.hotels_by_city.items():
        assert (
            min(h.price_per_night_inr for h in hotels) <= 4500
        ), f"no budget hotel in {city}"
        assert any(h.stars == 5 for h in hotels), f"no 5-star hotel in {city}"


def test_ids_are_unique():
    ds = get_dataset()
    assert len({f.flight_id for f in ds.flights}) == len(ds.flights)
    assert len({h.hotel_id for h in ds.hotels}) == len(ds.hotels)
    assert len({p.place_id for p in ds.places}) == len(ds.places)


def test_flights_are_plausible():
    for f in get_dataset().flights:
        assert f.source != f.destination
        assert 40 <= f.duration_minutes <= 360
        assert 1500 <= f.price_inr <= 20000
        assert f.stops == 0


def test_places_are_inside_india_and_close_to_their_city():
    ds = get_dataset()
    from travel_agent.utils import haversine_km

    for place in ds.places:
        city = ds.cities[place.city]
        assert (
            haversine_km(city.latitude, city.longitude, place.latitude, place.longitude)
            < 120
        ), place.name


@pytest.mark.parametrize(
    "text,expected",
    [
        ("bangalore", "Bengaluru"),
        ("New Delhi", "Delhi"),
        ("BOM", "Mumbai"),
        ("Goa, India", "Goa"),
        ("cochin", "Kochi"),
        ("Banaras", "Varanasi"),
        ("Bengalore", "Bengaluru"),
    ],
)
def test_city_aliases_and_typos(text, expected):
    assert resolve_city(text).name == expected


def test_unknown_city_lists_supported_ones():
    with pytest.raises(UnknownCityError) as error:
        resolve_city("Atlantis")
    assert "Supported cities" in str(error.value)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Historical", "heritage"),
        ("Temple", "spiritual"),
        ("Water Sports", "adventure"),
        ("Museum", "culture"),
        ("beach", "beach"),
    ],
)
def test_category_mapping(text, expected):
    assert canonical_category(text) == expected

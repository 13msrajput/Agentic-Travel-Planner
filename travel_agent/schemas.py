"""Pydantic models used across the project.

Four families live here:

1. Dataset records  - City, Flight, Hotel, Place (what the JSON files contain).
2. Requests         - TripRequest, ParsedRequest (what the user asks for).
3. Agent output     - TripDraft: the agent's decision, expressed as ids only.
4. Results          - TripPlan and friends: what the UI renders and users download.

The agent never writes prices or timings itself. It returns ids, and the
assembler looks everything up in the datasets, so the numbers on screen always
come from data rather than from a language model.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, computed_field, field_validator

from .config import MAX_TRAVELLERS, MAX_TRIP_DAYS, MIN_TRIP_DAYS, ROOM_OCCUPANCY
from .utils import MINUTES_PER_DAY, time_to_minutes

TravelStyle = Literal["budget", "comfort", "luxury"]
TimeOfDay = Literal["morning", "afternoon", "evening", "any"]


# --------------------------------------------------------------------------
# 1. Dataset records
# --------------------------------------------------------------------------


class City(BaseModel):
    name: str
    state: str = ""
    airport_code: str
    airport_name: str = ""
    latitude: float
    longitude: float
    best_season: str = ""
    aliases: list[str] = Field(default_factory=list)


class Flight(BaseModel):
    """One scheduled direct flight."""

    flight_id: str
    airline: str
    airline_code: str = ""
    flight_number: str
    source: str
    source_code: str = ""
    destination: str
    destination_code: str = ""
    departure_time: str  # "HH:MM", local time
    arrival_time: str  # "HH:MM", local time
    duration_minutes: int
    distance_km: int = 0
    price_inr: int  # economy fare per person, one way
    stops: int = 0
    operating_days: list[int] = Field(
        default_factory=lambda: list(range(7))
    )  # Monday = 0

    @property
    def departure_minutes(self) -> int:
        return time_to_minutes(self.departure_time)

    @property
    def arrival_minutes(self) -> int:
        return time_to_minutes(self.arrival_time)

    @property
    def arrives_next_day(self) -> bool:
        return self.departure_minutes + self.duration_minutes >= MINUTES_PER_DAY

    def runs_on(self, day: dt.date) -> bool:
        return day.weekday() in self.operating_days


class Hotel(BaseModel):
    hotel_id: str
    name: str
    city: str
    area: str = ""
    stars: int
    rating: float
    price_per_night_inr: int  # standard double room, indicative
    category: str = ""
    amenities: list[str] = Field(default_factory=list)


class Place(BaseModel):
    place_id: str
    name: str
    city: str
    category: str
    rating: float
    avg_visit_hours: float
    entry_fee_inr: int = 0  # per person, Indian adult
    latitude: float
    longitude: float
    best_time: TimeOfDay = "any"
    description: str = ""


class FlightOption(BaseModel):
    """A way of getting from A to B: one direct flight, or two flights with a layover."""

    option_id: str  # flight ids joined by '+', e.g. "6E2143" or "6E512+AI805"
    segments: list[Flight]
    price_per_person_inr: int
    total_duration_minutes: int
    layover_minutes: int = 0

    @computed_field
    @property
    def stops(self) -> int:
        return max(len(self.segments) - 1, 0)

    @computed_field
    @property
    def airline_label(self) -> str:
        names: list[str] = []
        for segment in self.segments:
            if segment.airline not in names:
                names.append(segment.airline)
        return " + ".join(names)

    @computed_field
    @property
    def flight_numbers(self) -> list[str]:
        return [s.flight_number for s in self.segments]

    @computed_field
    @property
    def source(self) -> str:
        return self.segments[0].source

    @computed_field
    @property
    def destination(self) -> str:
        return self.segments[-1].destination

    @computed_field
    @property
    def departure_time(self) -> str:
        return self.segments[0].departure_time

    @computed_field
    @property
    def arrival_time(self) -> str:
        return self.segments[-1].arrival_time

    @computed_field
    @property
    def via(self) -> Optional[str]:
        return self.segments[0].destination if len(self.segments) > 1 else None

    @property
    def departure_minutes(self) -> int:
        return self.segments[0].departure_minutes

    @property
    def arrival_minutes(self) -> int:
        return self.segments[-1].arrival_minutes

    @property
    def arrives_next_day(self) -> bool:
        return self.departure_minutes + self.total_duration_minutes >= MINUTES_PER_DAY


# --------------------------------------------------------------------------
# 2. Requests
# --------------------------------------------------------------------------


class TripRequest(BaseModel):
    """A fully specified trip, built from the form or from a parsed plain-English request."""

    origin: str
    destination: str
    start_date: dt.date
    num_days: int = Field(default=3, ge=MIN_TRIP_DAYS, le=MAX_TRIP_DAYS)
    travellers: int = Field(default=1, ge=1, le=MAX_TRAVELLERS)
    budget_inr: Optional[int] = Field(default=None, ge=0)
    travel_style: TravelStyle = "comfort"
    interests: list[str] = Field(default_factory=list)
    include_return_flight: bool = True
    notes: str = ""

    @field_validator("origin", "destination")
    @classmethod
    def _strip_city(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("City names cannot be empty.")
        return value

    @field_validator("budget_inr")
    @classmethod
    def _zero_means_no_limit(cls, value: Optional[int]) -> Optional[int]:
        return value or None

    @property
    def nights(self) -> int:
        return self.num_days - 1

    @property
    def end_date(self) -> dt.date:
        return self.start_date + dt.timedelta(days=self.num_days - 1)

    @property
    def rooms(self) -> int:
        return math.ceil(self.travellers / ROOM_OCCUPANCY)

    def to_prompt(self) -> str:
        """The request written out for the language model."""
        budget = (
            f"INR {self.budget_inr:,} for the whole group"
            if self.budget_inr
            else "not specified"
        )
        interests = (
            ", ".join(self.interests) if self.interests else "no particular preference"
        )
        lines = [
            "Plan this trip.",
            f"Origin: {self.origin}",
            f"Destination: {self.destination}",
            f"Start date: {self.start_date.isoformat()} ({self.start_date:%A})",
            f"Trip length: {self.num_days} days ({self.nights} nights)",
            (
                f"Return flight date: {self.end_date.isoformat()}"
                if self.include_return_flight
                else "Return flight: not needed"
            ),
            f"Travellers: {self.travellers} ({self.rooms} room{'s' if self.rooms > 1 else ''})",
            f"Travel style: {self.travel_style}",
            f"Total budget: {budget}",
            f"Interests: {interests}",
        ]
        if self.notes.strip():
            lines.append(f"Extra notes from the traveller: {self.notes.strip()}")
        return "\n".join(lines)


class ParsedRequest(BaseModel):
    """What the language model extracts from a plain-English request. Anything may be missing."""

    origin: Optional[str] = Field(
        default=None, description="Departure city, if the traveller said one"
    )
    destination: Optional[str] = Field(
        default=None, description="Destination city, if the traveller said one"
    )
    start_date: Optional[str] = Field(
        default=None,
        description="Start date as YYYY-MM-DD, resolved from the traveller's wording",
    )
    num_days: Optional[int] = Field(default=None, description="Trip length in days")
    travellers: Optional[int] = Field(
        default=None, description="Number of people travelling"
    )
    budget_inr: Optional[int] = Field(
        default=None, description="Total budget in rupees for the whole group"
    )
    travel_style: Optional[TravelStyle] = Field(
        default=None, description="budget, comfort or luxury"
    )
    interests: list[str] = Field(
        default_factory=list, description="Interests such as beaches, heritage, food"
    )
    include_return_flight: Optional[bool] = Field(
        default=None,
        description="False only if the traveller says they do not need a return flight",
    )
    notes: str = Field(
        default="", description="Anything else worth passing to the planner"
    )


# --------------------------------------------------------------------------
# 3. Agent output
# --------------------------------------------------------------------------


class DayDraft(BaseModel):
    day: int = Field(description="Day number, starting at 1")
    theme: str = Field(
        description="Short title for the day, for example 'Old Goa heritage and sunset at Fort Aguada'"
    )
    place_ids: list[str] = Field(
        description="Place ids from the discover_places or group_places_by_day tools, in visiting order"
    )
    note: str = Field(
        default="",
        description="One practical sentence: timing, weather adaptation or logistics",
    )


class TripDraft(BaseModel):
    """The agent's final decision. Ids only: prices and timings are filled in from the datasets."""

    origin: str = Field(description="Departure city")
    destination: str = Field(description="Destination city")
    start_date: str = Field(description="Outbound travel date, YYYY-MM-DD")
    num_days: int = Field(description="Trip length in days")
    travellers: int = Field(default=1, description="Number of travellers")
    travel_style: TravelStyle = Field(default="comfort")
    budget_inr: Optional[int] = Field(
        default=None,
        description="The traveller's total budget in rupees, if one was given",
    )
    outbound_flight_id: str = Field(
        description="option_id of the chosen outbound flight, exactly as search_flights returned it"
    )
    return_flight_id: Optional[str] = Field(
        default=None,
        description="option_id of the chosen return flight, or null if no return flight is needed",
    )
    hotel_id: str = Field(
        description="hotel_id of the chosen hotel, exactly as recommend_hotels returned it"
    )
    days: list[DayDraft] = Field(description="One entry per day of the trip")
    summary: str = Field(
        description="Two or three sentences describing the trip and why it suits the traveller"
    )
    reasoning: list[str] = Field(
        description="Three to five short points explaining the flight, hotel and itinerary choices"
    )
    tips: list[str] = Field(
        default_factory=list,
        description="Up to four practical tips specific to this trip",
    )


class FastDay(BaseModel):
    day: int = Field(description="Day number, starting at 1")
    theme: str = Field(
        description="Short title for the day, for example 'Old Goa heritage and sunset at Fort Aguada'"
    )
    note: str = Field(
        default="",
        description="One practical sentence about timing, weather or logistics",
    )


class FastChoice(BaseModel):
    """What the model decides in fast mode: which listed options to take, and the words around them."""

    outbound_flight_id: str = Field(
        description="id of the chosen outbound flight, copied exactly from the list"
    )
    return_flight_id: Optional[str] = Field(
        default=None,
        description="id of the chosen return flight, copied from the list, or null if none are listed",
    )
    hotel_id: str = Field(
        description="id of the chosen hotel, copied exactly from the list"
    )
    days: list[FastDay] = Field(
        description="A theme and a note for every day of the trip"
    )
    summary: str = Field(
        description="Two or three sentences describing the trip and why it suits the traveller"
    )
    reasoning: list[str] = Field(
        description="Three to five short points explaining the choices"
    )
    tips: list[str] = Field(
        default_factory=list, description="Up to four practical tips for this trip"
    )


# --------------------------------------------------------------------------
# 4. Results
# --------------------------------------------------------------------------


class DayWeather(BaseModel):
    date: dt.date
    condition: str
    temp_max_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    rain_probability_pct: Optional[int] = None
    rain_mm: Optional[float] = None
    wind_kmh: Optional[float] = None
    source: Literal["forecast", "last_year_same_dates", "unavailable"] = "forecast"
    advisory: str = ""


class PlannedActivity(BaseModel):
    place_id: str
    name: str
    category: str
    time_of_day: TimeOfDay = "any"
    duration_hours: float
    entry_fee_inr: int = 0
    rating: float = 0.0
    description: str = ""
    latitude: float
    longitude: float


class DayPlan(BaseModel):
    day_number: int
    date: dt.date
    theme: str
    activities: list[PlannedActivity] = Field(default_factory=list)
    weather: Optional[DayWeather] = None
    note: str = ""


class BudgetLine(BaseModel):
    label: str
    detail: str
    amount_inr: int


class BudgetBreakdown(BaseModel):
    flights_inr: int
    hotel_inr: int
    food_and_local_inr: int
    attractions_inr: int
    total_inr: int
    per_person_inr: int
    budget_limit_inr: Optional[int] = None
    within_budget: Optional[bool] = None
    balance_inr: Optional[int] = (
        None  # positive = money left over, negative = over budget
    )
    lines: list[BudgetLine] = Field(default_factory=list)


class TripPlan(BaseModel):
    """Everything the UI shows and the export buttons download."""

    title: str
    summary: str
    origin: str
    destination: str
    start_date: dt.date
    end_date: dt.date
    num_days: int
    nights: int
    travellers: int
    rooms: int
    travel_style: TravelStyle
    outbound: FlightOption
    return_flight: Optional[FlightOption] = None
    hotel: Hotel
    days: list[DayPlan]
    budget: BudgetBreakdown
    reasoning: list[str] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    engine: str = ""
    agent_trace: list[str] = Field(default_factory=list)
    elapsed_seconds: Optional[float] = None

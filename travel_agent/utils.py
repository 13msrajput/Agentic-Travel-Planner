"""Small helpers shared across the project: formatting, geometry and time parsing."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta

EARTH_RADIUS_KM = 6371.0088
MINUTES_PER_DAY = 24 * 60


# --------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------


def format_inr(amount: float | int | None) -> str:
    """Format a number as rupees with Indian digit grouping: 1234567 -> ₹12,34,567."""
    if amount is None:
        return "-"
    value = int(round(amount))
    sign = "-" if value < 0 else ""
    digits = str(abs(value))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups + [tail])
    return f"{sign}₹{digits}"


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points, in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------
# Dates and times
# --------------------------------------------------------------------------

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
)


def parse_date(value: str | date | datetime) -> date:
    """Turn an ISO string (or common alternatives), date or datetime into a date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Could not read '{value}' as a date. Use the YYYY-MM-DD format.")


def time_to_minutes(value: str) -> int:
    """'14:05' or '2:05 PM' -> minutes after midnight."""
    text = str(value).strip().upper()
    match = re.fullmatch(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*(AM|PM)?", text)
    if not match:
        raise ValueError(f"Could not read '{value}' as a time of day.")
    hours, minutes, meridiem = int(match.group(1)), int(match.group(2)), match.group(3)
    if meridiem == "PM" and hours < 12:
        hours += 12
    if meridiem == "AM" and hours == 12:
        hours = 0
    return (hours * 60 + minutes) % MINUTES_PER_DAY


def minutes_to_clock(total_minutes: int) -> str:
    """Minutes after midnight -> 'HH:MM' (wraps past midnight)."""
    total_minutes %= MINUTES_PER_DAY
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def format_duration(minutes: int) -> str:
    """150 -> '2h 30m'."""
    hours, mins = divmod(int(minutes), 60)
    if hours and mins:
        return f"{hours}h {mins:02d}m"
    return f"{hours}h" if hours else f"{mins}m"


def date_range(start: date, count: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(count)]


def short_date_range(start: date, end: date) -> str:
    """'12-14 Feb 2027' or '28 Feb - 2 Mar 2027'."""
    if start == end:
        return f"{start.day} {start:%b %Y}"
    if start.year == end.year and start.month == end.month:
        return f"{start.day}-{end.day} {end:%b %Y}"
    if start.year == end.year:
        return f"{start.day} {start:%b} - {end.day} {end:%b %Y}"
    return f"{start.day} {start:%b %Y} - {end.day} {end:%b %Y}"


def same_day_last_year(day: date) -> date:
    """The same calendar date one year earlier (29 Feb falls back to 28 Feb)."""
    try:
        return day.replace(year=day.year - 1)
    except ValueError:
        return day.replace(year=day.year - 1, day=28)


# --------------------------------------------------------------------------
# Text and numbers
# --------------------------------------------------------------------------


def clean_text(value: str) -> str:
    """Lower-case, trimmed and with repeated spaces collapsed. Used for matching names."""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def to_int(value, default: int = 0) -> int:
    """Best-effort int conversion that also copes with '₹4,800' style strings."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return int(round(value))
    digits = re.sub(r"[^\d.]", "", str(value))
    try:
        return int(round(float(digits))) if digits else default
    except ValueError:
        return default

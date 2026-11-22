"""Exception types, so callers can react to specific failures instead of a bare Exception."""


class TravelPlannerError(Exception):
    """Base class for every error this project raises on purpose."""


class DataError(TravelPlannerError):
    """A dataset file is missing, unreadable or has no usable records."""


class UnknownCityError(TravelPlannerError):
    """The requested city is not covered by the datasets."""


class WeatherServiceError(TravelPlannerError):
    """The weather API could not be reached or returned something unusable."""


class LLMConfigurationError(TravelPlannerError):
    """No API key, a missing provider package, or an unknown provider."""


class PlanningError(TravelPlannerError):
    """The planner could not produce a valid itinerary."""


class IncompleteRequestError(PlanningError):
    """A plain-English request is missing details we cannot guess (e.g. the destination)."""

    def __init__(self, message: str, missing: list[str]):
        super().__init__(message)
        self.missing = missing

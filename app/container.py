from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.data.source import build_data_source
from app.services.analytics_service import AnalyticsService
from app.services.forecast_service import ForecastService


@lru_cache(maxsize=1)
def get_forecast_service() -> ForecastService:
    settings = get_settings()
    return ForecastService(build_data_source(settings), settings)


@lru_cache(maxsize=1)
def get_analytics_service() -> AnalyticsService:
    settings = get_settings()
    return AnalyticsService(get_forecast_service(), settings)

from __future__ import annotations

from fastapi import APIRouter, Query

from app.container import get_analytics_service, get_forecast_service

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "StatsForecast AutoARIMA"}


@router.get("/clean_data")
def clean_data(
    category: str | None = Query(default=None),
    year: int | None = Query(default=None),
    extend: bool = Query(default=False),
) -> dict:
    return get_analytics_service().clean_data(category=category, year=year, extend=extend)


@router.get("/billing")
def billing(year: int | None = Query(default=None)) -> dict:
    return get_analytics_service().billing(year=year)


@router.get("/forecast")
def forecast(
    model: str = Query(default="autoarima"),
    category: str = Query(default="indexEnergy"),
    year: int = Query(...),
) -> dict:
    return get_forecast_service().forecast_response(model, category, year)


@router.get("/historical_forecast")
def historical_forecast(
    model: str = Query(default="autoarima"),
    category: str = Query(default="indexEnergy"),
    year: int | None = Query(default=None),
) -> dict:
    return get_forecast_service().historical_forecast(model, category, year)


@router.get("/evaluation")
def evaluation(
    model: str = Query(default="autoarima"),
    category: str = Query(default="indexEnergy"),
) -> dict:
    return get_forecast_service().evaluate(model, category)


@router.get("/forecast_fg")
def forecast_fg(year: int | None = Query(default=None)) -> dict:
    return get_forecast_service().forecast_fg(year)


@router.get("/forecast_compare")
def forecast_compare(
    year: int = Query(...),
    category: str = Query(default="indexEnergy"),
) -> dict:
    return get_forecast_service().forecast_compare(year, category)


@router.get("/future_insight")
def future_insight() -> dict:
    return get_analytics_service().future_insight()


@router.get("/var_correlation")
def variable_correlation() -> dict:
    return get_analytics_service().variable_correlation()

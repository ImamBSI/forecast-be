from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import get_settings
from app.services.forecast_service import ForecastError


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Forecast BE - StatsForecast AutoARIMA",
        description="Backend forecast realtime dengan FastAPI + StatsForecast (AutoARIMA).",
        version="1.0.0",
    )

    origins = list(settings.cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ForecastError)
    async def forecast_error_handler(_: Request, exc: ForecastError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(FileNotFoundError)
    async def file_not_found_handler(_: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    app.include_router(router, prefix=settings.api_prefix)

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "name": "Forecast BE",
            "model": "StatsForecast AutoARIMA",
            "docs": "/docs",
            "api": settings.api_prefix,
        }

    @app.get("/health")
    def root_health() -> dict[str, str]:
        return {"status": "ok", "model": "StatsForecast AutoARIMA"}

    return app


app = create_app()

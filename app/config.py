from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env_int(name: str, default: int | None) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    api_prefix: str
    data_source: str
    data_path: Path
    target_year: int | None
    kpi_target: float
    default_electricity_price: float
    default_gas_price: float
    gas_min_threshold: float
    gas_max_threshold: float
    amio_daily_max: float
    rofb_daily_max: float
    cors_origins: tuple[str, ...]
    season_length: int
    forecast_horizon: int
    confidence_level: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_path = Path(os.getenv("FORECAST_DATA_PATH", "data/clean_data.csv"))
    if not data_path.is_absolute():
        data_path = (BASE_DIR / data_path).resolve()

    origins_raw = os.getenv("FORECAST_CORS_ORIGINS", "*")
    origins = tuple(o.strip() for o in origins_raw.split(",") if o.strip()) or ("*",)

    return Settings(
        api_prefix="/bi-apps",
        data_source=os.getenv("FORECAST_DATA_SOURCE", "csv").strip().lower(),
        data_path=data_path,
        target_year=_env_int("FORECAST_TARGET_YEAR", None),
        kpi_target=_env_float("FORECAST_KPI_TARGET", 1.35),
        default_electricity_price=_env_float("DEFAULT_ELECTRICITY_PRICE", 1450.0),
        default_gas_price=_env_float("DEFAULT_GAS_PRICE", 120000.0),
        gas_min_threshold=_env_float("GAS_MIN_THRESHOLD", 7054.0),
        gas_max_threshold=_env_float("GAS_MAX_THRESHOLD", 9170.0),
        amio_daily_max=_env_float("AMIO_DAILY_MAX", 28.0),
        rofb_daily_max=_env_float("ROFB_DAILY_MAX", 22.0),
        cors_origins=origins,
        season_length=_env_int("FORECAST_SEASON_LENGTH", 12) or 12,
        forecast_horizon=_env_int("FORECAST_HORIZON", 120) or 120,
        confidence_level=_env_int("FORECAST_CONFIDENCE_LEVEL", 95) or 95,
    )

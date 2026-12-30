from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

from app.config import Settings
from app.data.source import CLEAN_VALUE_COLUMNS, DataSnapshot, DataSource

SUPPORTED_MODEL = "autoarima"
_MODEL_ALIASES = {
    "autoarima",
    "auto-arima",
    "statsforecast",
    "statsforecast-autoarima",
    "statsforecast_autoarima",
}
_CATEGORY_ALIASES = {
    "finishgood": "productKl",
    "finish_good": "productKl",
    "product": "productKl",
    "productkl": "productKl",
    "index_energy": "indexEnergy",
    "indexenergy": "indexEnergy",
    "natural_gas": "naturalGas",
    "naturalgas": "naturalGas",
    "electricity": "electricity",
}


class ForecastError(Exception):
    """Error domain forecast yang aman dikembalikan ke client (HTTP 422)."""


def normalize_model(model: str | None) -> str:
    value = (model or SUPPORTED_MODEL).strip().lower()
    if value not in _MODEL_ALIASES:
        raise ForecastError(
            f"Model '{model}' tidak didukung. Engine ini hanya memakai AutoARIMA (StatsForecast)."
        )
    return SUPPORTED_MODEL


def normalize_category(category: str) -> str:
    value = (category or "").strip()
    key = value.lower()
    if key not in _CATEGORY_ALIASES:
        raise ForecastError(
            f"Kategori '{category}' tidak dikenal. Pilihan: {', '.join(CLEAN_VALUE_COLUMNS)}."
        )
    normalized = _CATEGORY_ALIASES[key]
    if normalized not in CLEAN_VALUE_COLUMNS:
        raise ForecastError(f"Kategori '{category}' tidak tersedia di data bersih.")
    return normalized


def _clean_float(value: object, digits: int = 6) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _pick_columns(df: pd.DataFrame) -> tuple[str, str | None, str | None]:
    reserved = {"unique_id", "ds", "y", "cutoff"}
    value_col: str | None = None
    lo_col: str | None = None
    hi_col: str | None = None
    for col in df.columns:
        if col in reserved:
            continue
        lower = str(col).lower()
        if "-lo-" in lower or lower.endswith("-lo") or lower.endswith("_lo"):
            lo_col = col
        elif "-hi-" in lower or lower.endswith("-hi") or lower.endswith("_hi"):
            hi_col = col
        elif value_col is None:
            value_col = col
    if value_col is None:
        raise ForecastError("Output model tidak memiliki kolom nilai forecast.")
    return value_col, lo_col, hi_col


@dataclass
class _ModelOutput:
    latest_date: pd.Timestamp
    fitted: pd.DataFrame
    future: pd.DataFrame
    residual_std: float


class ForecastService:
    """Satu-satunya model: StatsForecast AutoARIMA (season_length=12)."""

    def __init__(self, data_source: DataSource, settings: Settings) -> None:
        self.data_source = data_source
        self.settings = settings
        self._model_cache: dict[tuple[str, str], _ModelOutput] = {}
        self._eval_cache: dict[tuple[str, str], tuple[dict[str, float], str]] = {}
        self._lock = threading.RLock()

    def _series(self, snapshot: DataSnapshot, category: str) -> pd.DataFrame:
        series = pd.DataFrame(
            {
                "unique_id": category,
                "ds": pd.to_datetime(snapshot.frame["date"]),
                "y": pd.to_numeric(snapshot.frame[category], errors="coerce"),
            }
        )
        series = series.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)
        if len(series) < self.settings.season_length:
            raise ForecastError(
                f"Data kategori {category} terlalu sedikit ({len(series)} observasi). "
                f"Butuh minimal {self.settings.season_length} bulan."
            )
        return series

    def _build_model_output(self, snapshot: DataSnapshot, category: str) -> _ModelOutput:
        series = self._series(snapshot, category)
        model = AutoARIMA(season_length=self.settings.season_length)
        sf = StatsForecast(models=[model], freq="MS", n_jobs=1)
        try:
            future_raw = sf.forecast(
                df=series,
                h=self.settings.forecast_horizon,
                level=[self.settings.confidence_level],
                fitted=True,
            )
            fitted_raw = sf.forecast_fitted_values()
        except Exception as exc:  # pragma: no cover - error dari library eksternal
            raise ForecastError(
                f"Gagal menjalankan AutoARIMA untuk {category}: {exc}"
            ) from exc

        value_col, lo_col, hi_col = _pick_columns(future_raw)
        future = pd.DataFrame(
            {
                "ds": pd.to_datetime(future_raw["ds"]),
                "yhat": pd.to_numeric(future_raw[value_col], errors="coerce"),
                "lower": pd.to_numeric(
                    future_raw[lo_col] if lo_col else future_raw[value_col],
                    errors="coerce",
                ),
                "upper": pd.to_numeric(
                    future_raw[hi_col] if hi_col else future_raw[value_col],
                    errors="coerce",
                ),
            }
        )
        future["lower"], future["upper"] = np.minimum(
            future["lower"], future["upper"]
        ), np.maximum(future["lower"], future["upper"])
        future = future.dropna(subset=["ds", "yhat"]).sort_values("ds").reset_index(drop=True)

        fitted_value_col = _pick_columns(fitted_raw)[0]
        fitted = pd.DataFrame(
            {
                "ds": pd.to_datetime(fitted_raw["ds"]),
                "yhat": pd.to_numeric(fitted_raw[fitted_value_col], errors="coerce"),
            }
        ).dropna(subset=["ds", "yhat"])
        fitted = fitted.sort_values("ds").reset_index(drop=True)

        merged = fitted.merge(series[["ds", "y"]], on="ds", how="left")
        residuals = (merged["y"] - merged["yhat"]).dropna()
        residual_std = (
            float(np.std(residuals.to_numpy(dtype=float), ddof=1))
            if len(residuals) > 1
            else 0.0
        )
        if not math.isfinite(residual_std) or residual_std <= 0:
            residual_std = float(np.std(series["y"].to_numpy(dtype=float))) or 0.0

        return _ModelOutput(
            latest_date=pd.Timestamp(series["ds"].max()),
            fitted=fitted,
            future=future,
            residual_std=residual_std,
        )

    def _get_model_output(self, snapshot: DataSnapshot, category: str) -> _ModelOutput:
        key = (snapshot.version, category)
        with self._lock:
            cached = self._model_cache.get(key)
            if cached is not None:
                return cached
            output = self._build_model_output(snapshot, category)
            self._model_cache[key] = output
            return output

    def forecast_category(self, category: str, year: int) -> list[dict[str, object]]:
        snapshot = self.data_source.load()
        normalized = normalize_category(category)
        output = self._get_model_output(snapshot, normalized)
        requested_year = int(year)
        latest_year = int(output.latest_date.year)
        z_value = 1.959963984540054 if self.settings.confidence_level == 95 else 1.96

        rows: dict[str, dict[str, object]] = {}

        if requested_year <= latest_year:
            fitted_year = output.fitted[output.fitted["ds"].dt.year == requested_year]
            for _, row in fitted_year.iterrows():
                yhat = float(row["yhat"])
                lower = max(0.0, yhat - z_value * output.residual_std)
                upper = max(lower, yhat + z_value * output.residual_std)
                ds = pd.Timestamp(row["ds"]).strftime("%Y-%m-%d")
                rows[ds] = {
                    "ds": ds,
                    "yhat": _clean_float(max(0.0, yhat)),
                    "yhat_lower": _clean_float(lower),
                    "yhat_upper": _clean_float(upper),
                    "source": "historical",
                }

        if requested_year >= latest_year:
            future_year = output.future[output.future["ds"].dt.year == requested_year]
            for _, row in future_year.iterrows():
                yhat = max(0.0, float(row["yhat"]))
                lower = max(0.0, min(float(row["lower"]), yhat))
                upper = max(yhat, float(row["upper"]))
                ds = pd.Timestamp(row["ds"]).strftime("%Y-%m-%d")
                rows[ds] = {
                    "ds": ds,
                    "yhat": _clean_float(yhat),
                    "yhat_lower": _clean_float(lower),
                    "yhat_upper": _clean_float(upper),
                    "source": "forecast",
                }

        result = [rows[key] for key in sorted(rows)]
        if not result:
            max_future_year = int(output.future["ds"].max().year) if not output.future.empty else latest_year
            raise ForecastError(
                f"Tidak ada forecast untuk tahun {requested_year}. "
                f"Tahun tersedia: historis <= {latest_year} atau forecast <= {max_future_year}."
            )
        return result

    def forecast_response(self, model: str, category: str, year: int) -> dict[str, object]:
        model_id = normalize_model(model)
        normalized = normalize_category(category)
        rows = self.forecast_category(normalized, year)
        return {
            "model": model_id,
            "category": normalized,
            "year": int(year),
            "forecast": rows,
        }

    def historical_forecast(
        self, model: str, category: str, year: int | None = None
    ) -> dict[str, object]:
        snapshot = self.data_source.load()
        normalized = normalize_category(category)
        target_year = year if year is not None else int(snapshot.frame["year"].max())
        return self.forecast_response(model, normalized, target_year)

    def forecast_fg(self, year: int | None) -> dict[str, object]:
        snapshot = self.data_source.load()
        target_year = year if year is not None else int(snapshot.frame["year"].max()) + 1
        rows = self.forecast_category("productKl", target_year)
        return {
            "year": int(target_year),
            "model": SUPPORTED_MODEL,
            "data": [
                {
                    "ds": row["ds"],
                    "yhat": row["yhat"],
                    "yhat_lower": row["yhat_lower"],
                    "yhat_upper": row["yhat_upper"],
                }
                for row in rows
            ],
        }

    def forecast_compare(self, year: int, category: str) -> dict[str, object]:
        snapshot = self.data_source.load()
        normalized = normalize_category(category)
        rows = self.forecast_category(normalized, year)
        actual_map = {
            pd.Timestamp(row["date"]).strftime("%Y-%m-%d"): _clean_float(row[normalized])
            for _, row in snapshot.frame.iterrows()
        }
        return {
            "year": int(year),
            "category": normalized,
            "model": SUPPORTED_MODEL,
            "value": [
                {
                    "date": str(row["ds"])[:7],
                    "forecast": row["yhat"],
                    "lower": row["yhat_lower"],
                    "upper": row["yhat_upper"],
                    "actual": actual_map.get(str(row["ds"])),
                }
                for row in rows
            ],
        }

    def _compute_metrics(self, actual: Iterable[float], predicted: Iterable[float]) -> dict[str, float]:
        y_true = np.asarray(list(actual), dtype=float)
        y_pred = np.asarray(list(predicted), dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true, y_pred = y_true[mask], y_pred[mask]
        if len(y_true) == 0:
            return {"MAE": 0.0, "RMSE": 0.0, "MAPE": 0.0}
        errors = y_true - y_pred
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        non_zero = np.abs(y_true) > 1e-9
        mape = (
            float(np.mean(np.abs(errors[non_zero] / y_true[non_zero])) * 100.0)
            if non_zero.any()
            else 0.0
        )
        return {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "MAPE": round(mape, 4),
        }

    def evaluate(self, model: str, category: str) -> dict[str, object]:
        normalize_model(model)
        snapshot = self.data_source.load()
        normalized = normalize_category(category)
        cache_key = (snapshot.version, normalized)
        with self._lock:
            if cache_key in self._eval_cache:
                metrics, cached_method = self._eval_cache[cache_key]
                return {
                    "model": SUPPORTED_MODEL,
                    "category": normalized,
                    "method": cached_method,
                    "evaluation": metrics,
                }

        series = self._series(snapshot, normalized)
        method = "backtest_12m"
        metrics: dict[str, float] | None = None

        test_start = series["ds"].max() - pd.DateOffset(months=11)
        train = series[series["ds"] < test_start]
        test = series[series["ds"] >= test_start]

        if len(train) >= 18 and len(test) > 0:
            try:
                sf = StatsForecast(
                    models=[AutoARIMA(season_length=self.settings.season_length)],
                    freq="MS",
                    n_jobs=1,
                )
                prediction_raw = sf.forecast(df=train, h=len(test))
                value_col = _pick_columns(prediction_raw)[0]
                prediction = pd.DataFrame(
                    {
                        "ds": pd.to_datetime(prediction_raw["ds"]),
                        "yhat": pd.to_numeric(prediction_raw[value_col], errors="coerce"),
                    }
                )
                merged = test.merge(prediction, on="ds", how="inner")
                if not merged.empty:
                    metrics = self._compute_metrics(merged["y"], merged["yhat"])
            except Exception:
                metrics = None

        if metrics is None:
            method = "in_sample_fitted"
            output = self._get_model_output(snapshot, normalized)
            merged = output.fitted.merge(series[["ds", "y"]], on="ds", how="inner")
            metrics = self._compute_metrics(merged["y"], merged["yhat"])

        with self._lock:
            self._eval_cache[cache_key] = (metrics, method)
        return {
            "model": SUPPORTED_MODEL,
            "category": normalized,
            "method": method,
            "evaluation": metrics,
        }

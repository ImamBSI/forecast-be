from __future__ import annotations

import calendar
import math
from typing import Any

import numpy as np
import pandas as pd

from app.config import Settings
from app.data.source import DataSource
from app.services.forecast_service import ForecastError, ForecastService

CORRELATION_VARS = ["electricity", "naturalGas", "indexEnergy", "productKl"]


def _round(value: float | int | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _compliance_status(within: int, total: int) -> str:
    if total == 0:
        return "no_data"
    if within == total:
        return "compliant"
    rate = (within / total) * 100
    if rate >= 75:
        return "mostly_compliant"
    if rate >= 50:
        return "partially_compliant"
    return "non_compliant"


class AnalyticsService:
    def __init__(self, forecast_service: ForecastService, settings: Settings) -> None:
        self.forecast_service = forecast_service
        self.settings = settings
        self.data_source: DataSource = forecast_service.data_source

    # ------------------------------------------------------------------ clean data
    def clean_data(
        self, category: str | None = None, year: int | None = None, extend: bool = False
    ) -> dict[str, Any]:
        snapshot = self.data_source.load()
        frame = snapshot.frame
        all_years = sorted({str(int(y)) for y in frame["year"].unique()})
        selected = frame
        if year is not None:
            selected = frame[frame["year"] == int(year)]

        rows: list[dict[str, Any]] = []
        for _, row in selected.iterrows():
            rows.append(
                {
                    "year": str(int(row["year"])),
                    "month": str(row["month"]).zfill(2),
                    "values": {
                        "electricity": _round(row["electricity"], 2),
                        "naturalGas": _round(row["naturalGas"], 2),
                        "productKl": _round(row["productKl"], 2),
                        "indexEnergy": _round(row["indexEnergy"], 6),
                    },
                    "costs": {
                        "electricity": _round(row["electricity_cost"], 2),
                        "naturalGas": _round(row["naturalGas_cost"], 2),
                    },
                }
            )
        return {"data": rows, "years": all_years, "extend": bool(extend)}

    # ------------------------------------------------------------------ billing
    def billing(self, year: int | None = None) -> dict[str, Any]:
        snapshot = self.data_source.load()
        frame = snapshot.frame
        target_year = int(year) if year is not None else int(frame["year"].max())
        selected = frame[frame["year"] == target_year]
        electricity: list[dict[str, Any]] = []
        natural_gas: list[dict[str, Any]] = []
        for _, row in selected.iterrows():
            date_label = f"{str(row['month']).zfill(2)}-{int(row['year'])}"
            elec = float(row["electricity"])
            gas = float(row["naturalGas"])
            elec_cost = float(row["electricity_cost"])
            gas_cost = float(row["naturalGas_cost"])
            electricity.append(
                {
                    "date": date_label,
                    "total_electricity": _round(elec, 2),
                    "total_cost": _round(elec_cost, 2),
                    "price_per_kwh": _round(elec_cost / elec, 4) if elec else 0.0,
                }
            )
            natural_gas.append(
                {
                    "date": date_label,
                    "total_gas": _round(gas, 2),
                    "total_cost": _round(gas_cost, 2),
                    "price_per_mmbtu": _round(gas_cost / gas, 4) if gas else 0.0,
                }
            )
        return {"year": target_year, "electricity": electricity, "naturalGas": natural_gas}

    # ------------------------------------------------------------------ correlation
    def _correlation_payload(self, corr: pd.DataFrame) -> dict[str, Any]:
        matrix: dict[str, dict[str, float]] = {}
        for row_name in corr.index:
            matrix[str(row_name)] = {
                str(col_name): _round(corr.loc[row_name, col_name], 6) or 0.0
                for col_name in corr.columns
            }
        pairs: list[tuple[str, str, float]] = []
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                value = float(corr.iloc[i, j])
                if math.isfinite(value):
                    pairs.append((str(cols[i]), str(cols[j]), value))
        if pairs:
            positive = max(pairs, key=lambda item: item[2])
            negative = min(pairs, key=lambda item: item[2])
        else:
            positive = (cols[0], cols[1] if len(cols) > 1 else cols[0], 0.0)
            negative = positive
        return {
            "matrix": matrix,
            "highest_positive": {
                "pair": [positive[0], positive[1]],
                "value": _round(positive[2], 6) or 0.0,
            },
            "highest_negative": {
                "pair": [negative[0], negative[1]],
                "value": _round(negative[2], 6) or 0.0,
            },
        }

    def _vif_payload(self, features_df: pd.DataFrame) -> list[dict[str, Any]]:
        features = list(features_df.columns)
        result: list[dict[str, Any]] = []
        for feature in features:
            y = features_df[feature].to_numpy(dtype=float)
            other_cols = [c for c in features if c != feature]
            if not other_cols:
                result.append({"feature": feature, "VIF": 1.0})
                continue
            x = features_df[other_cols].to_numpy(dtype=float)
            design = np.column_stack([np.ones(len(x)), x])
            try:
                coef, *_ = np.linalg.lstsq(design, y, rcond=None)
                pred = design @ coef
                ss_res = float(np.sum((y - pred) ** 2))
                ss_tot = float(np.sum((y - np.mean(y)) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                r2 = min(max(r2, 0.0), 1.0 - 1e-9)
                vif = 1.0 / (1.0 - r2)
            except Exception:
                vif = 1.0
            result.append({"feature": feature, "VIF": _round(vif, 4)})
        return result

    def variable_correlation(self) -> dict[str, Any]:
        snapshot = self.data_source.load()
        data = snapshot.frame[CORRELATION_VARS].apply(pd.to_numeric, errors="coerce").dropna()
        if len(data) < 2:
            raise ForecastError("Data tidak cukup untuk menghitung korelasi (minimal 2 baris).")

        pearson = data.corr(method="pearson")
        spearman = data.corr(method="spearman")

        feature_cols = ["electricity", "naturalGas", "productKl"]
        features_df = data[feature_cols].astype(float)
        y = data["indexEnergy"].to_numpy(dtype=float)
        x = features_df.to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        pred = design @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2_score = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        regression = {
            "intercept": _round(coef[0], 6) or 0.0,
            "coefficients": {
                feature: _round(coef[i + 1], 9) or 0.0
                for i, feature in enumerate(feature_cols)
            },
            "r2_score": _round(r2_score, 6) or 0.0,
        }

        return {
            "correlation": {
                "pearson": self._correlation_payload(pearson),
                "spearman": self._correlation_payload(spearman),
            },
            "regression": regression,
            "vif": self._vif_payload(features_df),
        }

    # ------------------------------------------------------------------ future insight
    def _latest_year(self, snapshot: Any) -> int:
        return int(snapshot.frame["year"].max())

    def _historical_prices(self, snapshot: Any, latest_year: int) -> tuple[float, float]:
        frame = snapshot.frame
        hist = frame[frame["year"] == latest_year]
        elec_total = float(hist["electricity"].sum())
        gas_total = float(hist["naturalGas"].sum())
        elec_price = (
            float(hist["electricity_cost"].sum()) / elec_total
            if elec_total > 0
            else self.settings.default_electricity_price
        )
        gas_price = (
            float(hist["naturalGas_cost"].sum()) / gas_total
            if gas_total > 0
            else self.settings.default_gas_price
        )
        return elec_price, gas_price

    def _electricity_anomalies(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        threshold_kw_day = self.settings.amio_daily_max + self.settings.rofb_daily_max
        details: list[dict[str, Any]] = []
        within = 0
        for row in rows:
            date = pd.Timestamp(str(row["ds"]))
            days = calendar.monthrange(date.year, date.month)[1]
            max_allowed = threshold_kw_day * 1000.0 * days
            forecast_value = float(row["yhat"])
            compliant = forecast_value <= max_allowed
            if compliant:
                within += 1
            details.append(
                {
                    "month": date.strftime("%Y-%m"),
                    "forecast_kwh": _round(forecast_value, 2),
                    "max_allowed_kwh": _round(max_allowed, 2),
                    "days_in_month": days,
                    "amio_max": self.settings.amio_daily_max,
                    "rofb_max": self.settings.rofb_daily_max,
                    "is_compliant": compliant,
                }
            )
        total = len(details)
        out_of_spec = total - within
        status = _compliance_status(within, total)
        if status == "compliant":
            recommendation = "Semua forecast listrik berada dalam batas kapasitas AMIO + ROFB."
        elif total:
            recommendation = (
                f"{out_of_spec} dari {total} bulan forecast listrik melebihi batas kapasitas "
                "AMIO + ROFB. Evaluasi kapasitas atau rencana konsumsi listrik."
            )
        else:
            recommendation = "Belum ada data forecast listrik."
        summary = {
            "status": status,
            "within_spec": within,
            "out_of_spec": out_of_spec,
            "total_months": total,
            "compliance_rate": round((within / total) * 100, 2) if total else 0.0,
            "avg_forecast": _round(float(np.mean([float(r["yhat"]) for r in rows])) if rows else 0.0, 2),
            "max_forecast": _round(max((float(r["yhat"]) for r in rows), default=0.0), 2),
            "amio_daily_max": self.settings.amio_daily_max,
            "rofb_daily_max": self.settings.rofb_daily_max,
            "recommendation": recommendation,
            "monthly_details": details,
        }
        return summary

    def _gas_anomalies(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        min_threshold = self.settings.gas_min_threshold
        max_threshold = self.settings.gas_max_threshold
        details: list[dict[str, Any]] = []
        within = 0
        below_min_count = 0
        above_max_count = 0
        for row in rows:
            date = pd.Timestamp(str(row["ds"]))
            forecast_value = float(row["yhat"])
            is_below = forecast_value < min_threshold
            is_above = forecast_value > max_threshold
            compliant = not is_below and not is_above
            if compliant:
                within += 1
            if is_below:
                below_min_count += 1
            if is_above:
                above_max_count += 1
            details.append(
                {
                    "month": date.strftime("%Y-%m"),
                    "forecast_mmbtu": _round(forecast_value, 2),
                    "min_threshold": min_threshold,
                    "max_threshold": max_threshold,
                    "is_compliant": compliant,
                    "is_below_min": is_below,
                    "is_above_max": is_above,
                }
            )
        total = len(details)
        out_of_spec = total - within
        status = _compliance_status(within, total)
        if status == "compliant":
            recommendation = "Semua forecast gas berada dalam batas operasional."
        elif total:
            recommendation = (
                f"{out_of_spec} dari {total} bulan forecast gas di luar batas operasional "
                f"({int(min_threshold)}-{int(max_threshold)} MMBTU). Tinjau perencanaan pasokan."
            )
        else:
            recommendation = "Belum ada data forecast gas."
        values = [float(r["yhat"]) for r in rows]
        return {
            "status": status,
            "within_spec": within,
            "out_of_spec": out_of_spec,
            "total_months": total,
            "compliance_rate": round((within / total) * 100, 2) if total else 0.0,
            "below_min_count": below_min_count,
            "above_max_count": above_max_count,
            "avg_forecast": _round(float(np.mean(values)) if values else 0.0, 2),
            "min_forecast": _round(min(values) if values else 0.0, 2),
            "max_forecast": _round(max(values) if values else 0.0, 2),
            "min_threshold": min_threshold,
            "max_threshold": max_threshold,
            "recommendation": recommendation,
            "monthly_details": details,
        }

    def future_insight(self) -> dict[str, Any]:
        snapshot = self.data_source.load()
        latest_year = self._latest_year(snapshot)
        target_year = self.settings.target_year or (latest_year + 1)

        forecasts: dict[str, list[dict[str, Any]]] = {}
        for category in ("indexEnergy", "electricity", "naturalGas", "productKl"):
            forecasts[category] = self.forecast_service.forecast_category(category, target_year)

        index_rows = forecasts["indexEnergy"]
        elec_rows = forecasts["electricity"]
        gas_rows = forecasts["naturalGas"]
        product_rows = forecasts["productKl"]

        def values(rows: list[dict[str, Any]]) -> list[float]:
            return [float(r["yhat"]) for r in rows if r.get("yhat") is not None]

        index_values = values(index_rows)
        product_values = values(product_rows)
        elec_values = values(elec_rows)
        gas_values = values(gas_rows)

        product_by_ds = {str(r["ds"]): float(r["yhat"]) for r in product_rows}
        total_energy_yearly = sum(
            float(row["yhat"]) * product_by_ds.get(str(row["ds"]), 0.0)
            for row in index_rows
            if row.get("yhat") is not None
        )
        avg_index = float(np.mean(index_values)) if index_values else 0.0
        avg_product = float(np.mean(product_values)) if product_values else 0.0

        peak_row = max(index_rows, key=lambda r: float(r.get("yhat") or 0.0)) if index_rows else None
        peak_value = float(peak_row["yhat"]) if peak_row else 0.0
        peak_month = {
            "month": str(peak_row["ds"])[:7] if peak_row else "-",
            "index_energy": _round(peak_value, 4),
        }

        # KPI outlook
        kpi_target = self.settings.kpi_target
        gap = avg_index - kpi_target
        kpi_outlook = {
            "target": kpi_target,
            "avg_forecast": _round(avg_index, 4),
            "status": "RED" if gap > 0 else "GREEN",
            "gap": _round(gap, 4),
        }

        # Capacity planning
        elec_peak_row = max(elec_rows, key=lambda r: float(r.get("yhat") or 0.0)) if elec_rows else None
        gas_peak_row = max(gas_rows, key=lambda r: float(r.get("yhat") or 0.0)) if gas_rows else None
        elec_peak_value = float(elec_peak_row["yhat"]) if elec_peak_row else 0.0
        gas_peak_value = float(gas_peak_row["yhat"]) if gas_peak_row else 0.0
        required_elec = sum(elec_values)
        required_gas = sum(gas_values)

        elec_anomalies = self._electricity_anomalies(elec_rows)
        gas_anomalies = self._gas_anomalies(gas_rows)

        capacity_planning = {
            "best_electricity_model": "autoarima",
            "best_natural_gas_model": "autoarima",
            "required_electricity_kwh": _round(required_elec, 2),
            "required_natural_gas_mmbtu": _round(required_gas, 2),
            "peak_load": {
                "electricity": {
                    "month": str(elec_peak_row["ds"])[:7] if elec_peak_row else None,
                    "value_kwh": _round(elec_peak_value, 2),
                },
                "natural_gas": {
                    "month": str(gas_peak_row["ds"])[:7] if gas_peak_row else None,
                    "value_mmbtu": _round(gas_peak_value, 2),
                },
            },
            "recommended_capacity_electricity_kwh": _round(elec_peak_value * 1.1, 2),
            "recommended_capacity_natural_gas_mmbtu": _round(gas_peak_value * 1.1, 2),
            "natural_gas_anomalies": gas_anomalies,
            "electricity_anomalies": elec_anomalies,
        }

        # Cost projection
        elec_price, gas_price = self._historical_prices(snapshot, latest_year)
        elec_cost = required_elec * elec_price
        gas_cost = required_gas * gas_price
        cost_projection = {
            "total_electricity_kwh": _round(required_elec, 2),
            "total_natural_gas_mmbtu": _round(required_gas, 2),
            "avg_price_per_kwh": _round(elec_price, 2),
            "avg_price_per_mmbtu": _round(gas_price, 2),
            "electricity_cost_est": _round(elec_cost, 2),
            "natural_gas_cost_est": _round(gas_cost, 2),
            "total_cost_est": _round(elec_cost + gas_cost, 2),
        }

        sum_product = sum(product_values)
        scenario_simulation = {
            "product_plus_10": _round(total_energy_yearly * 1.1, 2),
            "product_minus_5": _round(total_energy_yearly * 0.95, 2),
            "achieve_KPI_target": _round(kpi_target * sum_product, 2),
        }

        return {
            "summary": {
                "year": target_year,
                "avg_index_energy": _round(avg_index, 4),
                "avg_productKl": _round(avg_product, 2),
                "total_energy_yearly": _round(total_energy_yearly, 2),
                "peak_index_energy": _round(peak_value, 4),
                "peak_month": peak_month,
            },
            "kpi_outlook": kpi_outlook,
            "capacity_planning": capacity_planning,
            "cost_projection": cost_projection,
            "scenario_simulation": scenario_simulation,
        }

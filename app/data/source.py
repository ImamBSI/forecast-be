from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from app.config import Settings

CLEAN_VALUE_COLUMNS = ("electricity", "naturalGas", "indexEnergy", "productKl")


@dataclass(frozen=True)
class DataSnapshot:
    """Snapshot data bersih + versi (berubah kalau file/sumber berubah)."""

    frame: pd.DataFrame
    version: str


class DataSource(Protocol):
    def load(self) -> DataSnapshot:
        ...


_COLUMN_ALIASES = {
    "natural_gas": "naturalGas",
    "naturalgas": "naturalGas",
    "index_energy": "indexEnergy",
    "indexenergy": "indexEnergy",
    "product_kl": "productKl",
    "productkl": "productKl",
    "finishgood": "productKl",
    "finish_good": "productKl",
    "electricitycost": "electricity_cost",
    "electricitybill": "electricity_cost",
    "naturalgascost": "naturalGas_cost",
    "natural_gas_cost": "naturalGas_cost",
    "gascost": "naturalGas_cost",
}


def _normalize_clean_frame(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Data source kosong: tidak ada baris data.")

    frame = df.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.rename(
        columns={c: _COLUMN_ALIASES.get(c.lower(), c) for c in frame.columns}
    )

    required = ["year", "month", "electricity", "naturalGas", "productKl"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan di data source: " + ", ".join(missing)
        )

    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    month_extracted = frame["month"].astype(str).str.extract(r"(\d{1,2})")[0]
    frame["month"] = month_extracted.str.zfill(2)
    frame = frame.dropna(subset=["year", "month"]).copy()
    frame["year"] = frame["year"].astype(int)

    for col in CLEAN_VALUE_COLUMNS:
        if col not in frame.columns:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    frame = frame.dropna(subset=["electricity", "naturalGas", "productKl"]).copy()

    formula_index = (
        frame["electricity"] * 0.0036 + frame["naturalGas"] * 1.055056
    ) / frame["productKl"].replace(0, np.nan)
    if frame["indexEnergy"].isna().all():
        frame["indexEnergy"] = formula_index
    else:
        frame["indexEnergy"] = frame["indexEnergy"].fillna(formula_index)

    # Biaya listrik & gas: pakai kolom cost kalau ada, kalau tidak derive dari tarif default.
    if "electricity_cost" not in frame.columns:
        frame["electricity_cost"] = np.nan
    if "naturalGas_cost" not in frame.columns:
        frame["naturalGas_cost"] = np.nan
    frame["electricity_cost"] = pd.to_numeric(
        frame["electricity_cost"], errors="coerce"
    )
    frame["naturalGas_cost"] = pd.to_numeric(
        frame["naturalGas_cost"], errors="coerce"
    )
    frame["electricity_cost"] = frame["electricity_cost"].fillna(
        frame["electricity"] * settings.default_electricity_price
    )
    frame["naturalGas_cost"] = frame["naturalGas_cost"].fillna(
        frame["naturalGas"] * settings.default_gas_price
    )

    frame["date"] = pd.to_datetime(
        dict(year=frame["year"], month=frame["month"].astype(int), day=1)
    )
    frame = (
        frame.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )

    columns = [
        "date",
        "year",
        "month",
        "electricity",
        "naturalGas",
        "indexEnergy",
        "productKl",
        "electricity_cost",
        "naturalGas_cost",
    ]
    return frame[columns]


class CSVDataSource:
    """Adapter CSV. File dicek mtime+size tiap request, jadi perubahan file langsung terbaca."""

    def __init__(self, path: Path, settings: Settings) -> None:
        self.path = path
        self.settings = settings
        self._lock = threading.Lock()
        self._cached_version: str | None = None
        self._cached_snapshot: DataSnapshot | None = None

    def load(self) -> DataSnapshot:
        if not self.path.exists():
            raise FileNotFoundError(
                f"File data tidak ditemukan: {self.path}. Salin .env.example ke .env atau siapkan CSV."
            )

        stat = self.path.stat()
        version = f"{stat.st_mtime_ns}:{stat.st_size}"
        with self._lock:
            if self._cached_version == version and self._cached_snapshot is not None:
                return self._cached_snapshot

            raw = pd.read_csv(self.path)
            frame = _normalize_clean_frame(raw, self.settings)
            snapshot = DataSnapshot(frame=frame, version=version)
            self._cached_version = version
            self._cached_snapshot = snapshot
            return snapshot


def build_data_source(settings: Settings) -> DataSource:
    if settings.data_source in {"csv", "file"}:
        return CSVDataSource(settings.data_path, settings)
    raise ValueError(
        f"FORECAST_DATA_SOURCE '{settings.data_source}' belum didukung. "
        "Tambahkan adapter baru di app/data/source.py (implementasi method load)."
    )

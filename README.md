# Forecast BE

Backend forecast berbasis **FastAPI** dengan satu model: **StatsForecast AutoARIMA** (seasonal bulanan, `season_length=12`).

## Fitur

- Semua endpoint kompatibel dengan frontend `bi-app` di bawah prefix `/bi-apps/api`.
- Data dibaca "realtime" dari adapter CSV: setiap request mengecek `mtime + size` file, jadi perubahan file data langsung dipakai tanpa restart.
- Model di-cache per versi data + kategori; cache otomatis invalid saat file data berubah.
- Data adapter dipisah di `app/data/source.py` sehingga nanti mudah ditambah adapter PostgreSQL/MySQL/REST API.
- Sample data 2021-2025 ada di `data/clean_data.csv`.

## Endpoint

| Endpoint | Query | Keterangan |
|---|---|---|
| `GET /bi-apps/health` | - | Cek status |
| `GET /bi-apps/clean_data` | `category?, year?, extend?` | Data bersih bulanan |
| `GET /bi-apps/billing` | `year?` | Data billing listrik & gas |
| `GET /bi-apps/forecast` | `model=autoarima, category, year` | Forecast 12 bulan untuk tahun terpilih |
| `GET /bi-apps/historical_forecast` | `model=autoarima, category, year?` | Historical/fitted forecast |
| `GET /bi-apps/evaluation` | `model=autoarima, category` | MAE, RMSE, MAPE (backtest 12 bulan) |
| `GET /bi-apps/forecast_fg` | `year?` | Forecast Finish Good (productKl) |
| `GET /bi-apps/forecast_compare` | `year, category` | Forecast satu model + interval |
| `GET /bi-apps/future_insight` | - | Ringkasan, KPI, kapasitas, biaya |
| `GET /bi-apps/var_correlation` | - | Korelasi, regresi, VIF |

Kategori: `indexEnergy`, `electricity`, `naturalGas`, `productKl` (`finishGood` dialias ke `productKl`).

## Setup (jalankan sendiri di terminal)

> Saya tidak menjalankan command apa pun; berikut command yang perlu Anda jalankan.

```powershell
cd C:\Users\imam.septa\Documents\Code\forecast-be
# Disarankan Python 3.11 atau 3.12 (numba/statsforecast belum selalu support versi terbaru)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --port 5051
```

Buka dokumentasi interaktif di `http://localhost:5051/docs`.

Frontend (`bi-app`) memakai `BI_APPS_API=http://localhost:5051` dan proxy Vite sudah diarahkan ke port 5051:

```powershell
cd C:\Users\imam.septa\Documents\Code\bi-app
npm run dev
```

## Format CSV data

Kolom wajib:

```csv
year,month,electricity,naturalGas,productKl,indexEnergy
2025,01,1050000,8200,11200,1.31
```

- `month` boleh `1` atau `01`.
- `indexEnergy` opsional; kalau kosong dihitung dari `(electricity*0.0036 + naturalGas*1.055056) / productKl`.
- `electricity_cost` dan `naturalGas_cost` opsional; kalau kosong dihitung dari tarif default di `.env`.

## Bentuk response `clean_data`

```json
{
  "data": [
    {
      "year": "2021",
      "month": "01",
      "values": {
        "electricity": 739255.48,
        "naturalGas": 8393.78,
        "productKl": 8393.78,
        "indexEnergy": 1.372114
      },
      "costs": {
        "electricity": 997994900.13,
        "naturalGas": 881347132.82
      }
    }
  ],
  "years": ["2021", "2022", "2023", "2024", "2025"]
}
```

## Mengganti sumber data (DB/API)

Tambahkan class baru di `app/data/source.py` yang mengimplementasikan `load() -> DataSnapshot`, lalu daftarkan di `build_data_source()`. Service forecast/analytics tidak perlu diubah karena hanya bergantung pada `DataSnapshot.frame`.

## Catatan model

AutoARIMA adalah satu-satunya estimator yang dipakai untuk semua kategori. Forecast tahun historis memakai fitted values (one-step-ahead), tahun berjalan/ke depan memakai forecast out-of-sample dengan interval kepercayaan 95%.

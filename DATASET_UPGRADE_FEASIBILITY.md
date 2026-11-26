# MonsoonVerse AI — Dataset Upgrade Feasibility Report

## Project Inspection Summary

### Current Dataset (`india_climate_train.nc`)
- **Date Range**: 2005-01-01 to 2021-12-31 (6,209 days)
- **Grid**: 32 × 36, lat 6.5–37.5 (south→north), lon 65.5–100.5 (west→east)
- **Dynamic Channels** (6): t2m (K), tp (mm/day), u10 (m/s), v10 (m/s), msl (Pa), tcwv (kg/m²)
- **Static Channels** (2): land_sea_mask, orography_m
- **Size**: 117 MB compressed, 172 MB uncompressed
- **No missing values**: NaN/Inf = 0
- **Source**: WeatherBench2 (ERA5 1° conservative regrid) + ARCO-ERA5 for validation dates

### Current Preprocessing (`preprocess.py`)
- Normalization: channel-wise mean/std from `stats.json`
- Sequences: 3-day input → 1-day target
- Chronological splits: 80/10/10 (4964/621/621)
- Climatology: 366-day smoothed baseline
- Output: `preprocessed_data.npz` (646 MB)

### API Contract (Must Preserve)
- `POST /health` → `{"status": "ready", "model_name": "..."}`
- `POST /simulate` with `init_states[3,6,32,36]`, `doy_sincos[2]`, `steps`, `perturbation[6,32,36]|null`
- Response: `rollout[steps,6,32,36]`, `inference_ms`
- **Physical units on wire** (never normalized)
- CPU only, 6 GB RAM, 4 cores, offline, 10-step < 5s

---

## Data Sources for 2000–2026

### 1. WeatherBench2 (ERA5 1° Conservative) — `gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr`
- **Coverage**: 1959-01-01 to 2023-01-10 (6-hourly)
- **Variables**: All 6 required channels
- **Access**: Public, anonymous via `fsspec`/`zarr` (no credentials needed)
- **Grid**: 1° integer-degree centers, then regridded to 0.5° half-degree centers by averaging 4 surrounding integer points

### 2. ARCO-ERA5 (0.25° Hourly) — `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`
- **Coverage**: 1940 to near-real-time (~5 days latency)
- **Variables**: All 6 required channels (different naming for precipitation)
- **Access**: Public, anonymous via `fsspec`/`zarr` (no credentials needed)
- **Grid**: 0.25°, must be regridded to 1° integer then to 0.5° contract grid

### Variables Mapping
| Contract Channel | WB2 Variable | ARCO Variable | Processing |
|---|---|---|---|
| t2m | 2m_temperature | 2m_temperature | Daily mean of 00/06/12/18 UTC |
| tp | total_precipitation_6hr | total_precipitation | Daily sum (WB2: 6-hr accumulations; ARCO: 24 hourly) |
| u10 | 10m_u_component_of_wind | 10m_u_component_of_wind | Daily mean of 00/06/12/18 UTC |
| v10 | 10m_v_component_of_wind | 10m_v_component_of_wind | Daily mean of 00/06/12/18 UTC |
| msl | mean_sea_level_pressure | mean_sea_level_pressure | Daily mean of 00/06/12/18 UTC |
| tcwv | total_column_water_vapour | total_column_water_vapour | Daily mean of 00/06/12/18 UTC |

### Static Fields
From WB2: `land_sea_mask` (0–1) and `geopotential_at_surface / 9.80665` → orography_m
Regridded same way as dynamic fields.

---

## Download Plan & Storage Estimate

### Temporal Coverage Target
| Period | Source | Days | Status |
|---|---|---|---|
| 2000-01-01 to 2023-01-10 | WB2 (6-hourly) | ~8,410 | Available |
| 2023-01-11 to 2026-latest | ARCO (hourly) | ~1,400+ | Available (check latest) |
| **Total** | | **~9,810+** | |

### Storage Requirements
- **Per day**: 6 channels × 32 × 36 × 4 bytes = ~27.6 KB
- **9,810 days**: ~271 MB uncompressed
- **With chunking/overhead**: ~500 MB raw NPZ chunks
- **Final NetCDF (compressed)**: ~200 MB

### Download Strategy (from `build_dataset.py`)
1. **Chunked downloads**: 120-day chunks for WB2, per-date for ARCO
2. **Resume support**: Check if chunk file exists before downloading
3. **Retry logic**: 4 attempts with exponential backoff
4. **Validation**: Check for NaN/Inf, duplicate dates, gaps
5. **No credentials needed**: Both sources are public/anonymous

---

## Required New Files

### 1. `download_era5.py`
- Downloads WB2 data in chunks (2000-01-01 to 2023-01-10)
- Downloads ARCO data per date (2023-01-11 to latest available)
- Resume support, validation, logging
- Outputs: `data/chunks/wb2_YYYYMMDD_YYYYMMDD.npz`, `data/chunks/arco_YYYYMMDD.npz`

### 2. `verify_downloads.py`
- Validates each chunk: shape, NaN/Inf, units, coordinate consistency
- Checks for gaps, duplicates
- Generates validation report

### 3. `merge_climate_data.py`
- Merges all chunks chronologically
- Regrids ARCO 0.25° → 1° integer → 0.5° contract grid (per `build_dataset.py`)
- Creates `india_climate_2000_2026.nc` with same structure as original
- Computes new `stats.json` from training period only
- Preserves static fields

### 4. `validate_new_dataset.py`
- Complete validation report matching Phase 6 requirements
- Actual date range, missing dates, dimensions, units, NaN/Inf
- Train/val/test split verification (no leakage)
- Comparison with original dataset overlap period (2005-2021)

---

## Critical Considerations

### ⚠️ 2026 Data Completeness
- **ARCO has ~5 day latency** — latest date will be ~5 days ago
- **Do NOT fabricate data** for missing 2026 dates
- Report actual last available date in validation

### ⚠️ Precipitation Units
- WB2: `total_precipitation_6hr` in meters (6-hr accumulations ending 06/12/18/00) → sum × 1000 = mm/day
- ARCO: `total_precipitation` in meters (hourly) → sum × 1000 = mm/day
- **Must verify both produce consistent mm/day values**

### ⚠️ Regridding Consistency
- WB2: already 1° conservative → half-degree by 4-point mean
- ARCO: 0.25° → 1° integer (5-point box mean with weights [0.5,1,1,1,0.5]/4) → half-degree (4-point mean)
- **Must match original dataset exactly for 2005-2021 overlap**

### ⚠️ Train/Val/Test Splits
- Original: 2005-2021 split at 80/10/10
- New: Must define training period (e.g., 2000-2023) and hold out 2024+ for validation
- **Never use future data for training normalization stats**

### ⚠️ Preserve Original Files
- Keep `india_climate_train.nc` unchanged
- Keep `stats.json` unchanged
- Keep `preprocessed_data.npz` unchanged
- New files: `india_climate_2000_2026.nc`, `stats_2000_2026.json`, `preprocessed_2000_2026.npz`

---

## Next Steps (Awaiting Approval)

1. **Create download scripts** (`download_era5.py`, `verify_downloads.py`, `merge_climate_data.py`)
2. **Run feasibility test**: Download one small chunk (e.g., 2000-01-01 to 2000-01-10) to verify access
3. **Full download**: If test succeeds, download 2000-2023 from WB2 in chunks
4. **ARCO download**: Download 2023-01-11 to latest available
5. **Merge & validate**: Create unified dataset
6. **Preprocess**: New preprocessing with updated stats
7. **Train**: New model on extended dataset (only after validation passes)

---

## Commands to Test Access (Run After Approval)

```bash
# Test WB2 access (small chunk)
python -c "
from monsoon_r1.build_dataset import wb2_daily
import datetime as dt
data, days = wb2_daily(dt.date(2000,1,1), dt.date(2000,1,10), workers=2)
print('WB2 test:', data.shape, days[0], days[-1])
"

# Test ARCO access (single date)
python -c "
from monsoon_r1.build_dataset import arco_daily
import datetime as dt
data = arco_daily([dt.date(2023,1,15)], workers=2)
print('ARCO test:', data.shape)
"
```

---

**Ready to proceed with script creation and test downloads upon your approval.**
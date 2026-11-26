# MonsoonVerse AI — Project Status

## Phase 1: Inspect Project — ✅ COMPLETE

### Files Located & Verified:
- ✅ `india_climate_train.nc` (117 MB, 6209 days, 6 channels, 32×36 grid, 2 static channels)
- ✅ `stats.json` (mean/std per channel for normalization)
- ✅ `serve.py` (starter FastAPI server from organizer template)
- ✅ `API_CONTRACT.md` (exact API specification)
- ✅ `monsoon_r1` package (schema validator, scoring, contract, build_dataset)

### Dataset Verified:
- **Time range**: 2005-01-01 to 2021-12-31 (6209 days)
- **Channels**: t2m (K), tp (mm/day), u10 (m/s), v10 (m/s), msl (Pa), tcwv (kg/m²)
- **Grid**: 32×36, lat 6.5–37.5, lon 65.5–100.5
- **Static channels**: land_sea_mask, orography_m
- **Normalization stats**: Available in stats.json

### API Contract Verified:
- POST /health → {"status": "ready", "model_name": "..."}
- POST /simulate with init_states [3,6,32,36], doy_sincos [2], steps, perturbation [6,32,36] or null
- Response: rollout [steps,6,32,36], inference_ms
- Units: Physical (never normalized on wire)
- 10-step inference < 5 seconds
- CPU only, 6 GB RAM, 4 cores, offline

### Starter Server Tested:
- ✅ Schema validator passes all checks (JSON lists + base64, no perturbation, warm_ocean, null perturbation)

---

## Phase 2: Data Preprocessing — ✅ COMPLETE

### Completed Tasks:
- ✅ Created preprocessing pipeline (`preprocess.py`)
- ✅ Loaded NetCDF data (6209 days, 6 channels, 32×36)
- ✅ Verified no missing values (NaN/Inf = 0)
- ✅ Normalized using stats.json mean/std per channel
- ✅ Created chronological train/val/test splits (4964/621/621)
- ✅ Created temporal sequences (3-day input → 1-day target)
- ✅ Clipped negative rainfall to 0
- ✅ Computed climatology baseline (366 days, smoothed)
- ✅ Extracted static fields (land_sea_mask, orography_m)
- ✅ Saved preprocessed data to `preprocessed_data.npz`

---

## Phase 3: Deep Learning Model — ⏳ PENDING
- [ ] Build residual CNN model
- [ ] Train on CPU
- [ ] Validate performance
- [ ] Save best checkpoint

---

## Phase 4: Forecasting Engine — ⏳ PENDING
- [ ] Implement autoregressive multi-step forecasting
- [ ] Support 10-step forecasts
- [ ] Monitor numerical stability

---

## Phase 5: Climate Experiments — ⏳ PENDING
- [ ] Normal monsoon
- [ ] Warm Bay of Bengal perturbation
- [ ] Weaker Arabian Sea winds perturbation
- [ ] Zero perturbation test
- [ ] Difference maps

---

## Phase 6: API — ⏳ PENDING
- [ ] Replace simulate() with trained model
- [ ] Load model weights at startup
- [ ] Input validation
- [ ] Performance measurement

---

## Phase 7: Dashboard — ⏳ PENDING
- [ ] Overview
- [ ] Climate Simulation Lab
- [ ] India Climate Map
- [ ] Multiverse Experiment Lab
- [ ] Heavy Rainfall Intelligence
- [ ] Climate Impact Intelligence
- [ ] Model Diagnostics

---

## Phase 8: Evaluation — ⏳ PENDING
- [ ] Persistence baseline
- [ ] Climatology baseline
- [ ] RMSE, MAE, Correlation
- [ ] Heavy rainfall CSI
- [ ] Day 1, 4, 8 performance
- [ ] Beat persistence at day 4

---

## Phase 9: Testing — ⏳ PENDING
- [ ] Dataset loading tests
- [ ] Preprocessing tests
- [ ] Model output shape tests
- [ ] Numerical stability tests
- [ ] Multi-step forecasting tests
- [ ] Zero perturbation test
- [ ] Localized perturbation test
- [ ] API health test
- [ ] API simulation test
- [ ] CPU inference test
- [ ] 10-step performance test
- [ ] Output format test
- [ ] Organizer validator test

---

## Phase 10: Documentation — ⏳ PENDING
- [ ] Professional README
- [ ] Two-page PDF brief

---

## Current Model Performance: N/A (not trained yet)

## Known Bugs: None yet

## Remaining Competition Requirements:
1. Train a working model that beats persistence at day 4
2. Stable 10-step inference < 5s on CPU
3. Perturbation experiments working
4. Pass organizer schema validator
5. Interactive dashboard with real results
6. Complete documentation
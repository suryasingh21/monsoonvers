#!/usr/bin/env python3
"""
Download ERA5 data from WeatherBench2 (WB2) and ARCO-ERA5 for MonsoonVerse AI.

Sources:
- WB2: gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr
  Coverage: 1959-01-01 to 2023-01-10 (6-hourly)
  Variables: 2m_temperature, total_precipitation_6hr, 10m_u_component_of_wind,
             10m_v_component_of_wind, mean_sea_level_pressure, total_column_water_vapour

- ARCO: gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3
  Coverage: 1940 to near-real-time (~5 day latency) (hourly)
  Variables: 2m_temperature, total_precipitation, 10m_u_component_of_wind,
             10m_v_component_of_wind, mean_sea_level_pressure, total_column_water_vapour

Target grid: 32x36 half-degree centers at lat 6.5..37.5, lon 65.5..100.5
Contract channels: t2m(K), tp(mm/day), u10(m/s), v10(m/s), msl(Pa), tcwv(kg/m2)

Usage:
    python download_era5.py wb2 --start 2000-01-01 --end 2023-01-10 --out-dir data/chunks --chunk-days 120
    python download_era5.py arco --start 2023-01-11 --end 2024-12-31 --out-dir data/chunks
    python download_era5.py test-wb2    # Quick test: 10 days
    python download_era5.py test-arco   # Quick test: 1 day
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTS (matching monsoon_r1.build_dataset and contract)
# =============================================================================
CHANNELS = ["t2m", "tp", "u10", "v10", "msl", "tcwv"]
NC = len(CHANNELS)
LAT = np.arange(6.5, 37.5 + 1e-9, 1.0)   # 32 points: 6.5, 7.5, ..., 37.5
LON = np.arange(65.5, 100.5 + 1e-9, 1.0)  # 36 points: 65.5, 66.5, ..., 100.5
NLAT, NLON = 32, 36

# WB2: integer-degree window needed for half-degree centers 6.5..37.5 / 65.5..100.5
INT_LAT = np.arange(6, 39)      # 33 points: 6..38
INT_LON = np.arange(65, 102)    # 37 points: 65..101

WB2_URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr"
ARCO_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"

WB2_VARS = [
    "2m_temperature",
    "total_precipitation_6hr",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
    "total_column_water_vapour"
]
ARCO_VARS = [
    "2m_temperature",
    "total_precipitation",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
    "total_column_water_vapour"
]

# For ARCO 0.25° grid: we need lat 5.5..38.5, lon 64.5..101.5
# lat desc: 90, 89.75, ..., -90  -> 5.5 is row (90-5.5)/0.25 = 338
# lon: 0, 0.25, ..., 359.75     -> 64.5 is col 64.5/0.25 = 258
ARCO_LAT0 = 90.0 - 38.5  # 51.5
ARCO_LON0 = 64.5
ARCO_R0 = int((90.0 - 38.5) / 0.25)  # 338
ARCO_C0 = int(64.5 / 0.25)            # 258
ARCO_R1 = ARCO_R0 + 4 * 32 + 5        # 338 + 133 = 471
ARCO_C1 = ARCO_C0 + 4 * 36 + 5        # 258 + 149 = 407

# Box weights for 0.25° -> 1° regridding
BOX_W = np.array([0.5, 1.0, 1.0, 1.0, 0.5]) / 4.0

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def half_degree_from_int(x: np.ndarray) -> np.ndarray:
    """[..., 33(lat), 37(lon)] integer-degree -> [..., 32, 36] half-degree by 4-point mean."""
    return 0.25 * (x[..., :-1, :-1] + x[..., 1:, :-1] + x[..., :-1, 1:] + x[..., 1:, 1:])


def box1deg_from_quarter(x: np.ndarray) -> np.ndarray:
    """[..., lat_0.25, lon_0.25] covering 5.5..38.5 / 64.5..101.5 -> [..., 33, 37] integer-degree means."""
    # x shape: [..., 133, 149] (5.5 to 38.5 step 0.25 = 133 rows; 64.5 to 101.5 = 149 cols)
    nlat, nlon = 33, 37
    out_shape = x.shape[:-2] + (nlat, nlon)
    out = np.zeros(out_shape, dtype=np.float32)
    for i in range(nlat):
        for j in range(nlon):
            blk = x[..., 4*i:4*i+5, 4*j:4*j+5]
            out[..., i, j] = np.einsum("...ab,a,b->...", blk, BOX_W, BOX_W)
    return out


def open_zarr_group(url: str):
    """Open a zarr group from GCS with anonymous credentials and read timeout."""
    import zarr
    from zarr.storage import FsspecStore
    import ssl, certifi
    import os
    # Set certifi CA bundle as default for this process
    os.environ["SSL_CERT_FILE"] = certifi.where()
    os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

    ctx = ssl.create_default_context(cafile=certifi.where())
    store = FsspecStore.from_url(
        url,
        storage_options={
            "token": "anon",
            "timeout": 60,          # 60 second read timeout for GCS requests
            "default_cache_type": "none",
            "default_block_size": 2**20,
            "ssl": ctx
        },
        read_only=True
    )
    return zarr.open_group(store=store, mode="r")


def _read_with_retry(read_fn, *args, max_attempts=4, base_delay=10, **kwargs):
    """Execute a read function with exponential backoff retry."""
    last_exc = None
    for attempt in range(max_attempts):
        try:
            return read_fn(*args, **kwargs)
        except Exception as e:
            last_exc = e
            if attempt < max_attempts - 1:
                delay = base_delay * (attempt + 1)
                logger.warning(f"  Read attempt {attempt+1}/{max_attempts} failed: {type(e).__name__}: {e}. Retrying in {delay}s...")
                time.sleep(delay)
            else:
                logger.error(f"  Read failed after {max_attempts} attempts: {type(last_exc).__name__}: {last_exc}")
    raise last_exc


def wb2_read_var_chunk(var: str, block_days: List[dt.date], g) -> np.ndarray:
    """
    Read one variable for a block of days from WB2.
    Returns: [n_days, 33, 37] on integer-degree grid (lat 6..38, lon 65..101)
    """
    t0 = dt.datetime(1959, 1, 1)
    lat_i = INT_LAT + 90           # WB2 lat is -90..90 ascending
    lon_i = INT_LON % 360          # WB2 lon is 0..359

    i0 = int((dt.datetime.combine(block_days[0], dt.time()) - t0).total_seconds() // 21600)
    # +1 for the closing 00Z step of the last day's precipitation
    n_steps = len(block_days) * 4 + 1

    def _do_read():
        a = np.asarray(
            g[var][i0:i0 + n_steps, lon_i[0]:lon_i[-1] + 1, lat_i[0]:lat_i[-1] + 1],
            dtype=np.float32
        )  # [n_steps, lon, lat]
        a = a.transpose(0, 2, 1)  # [n_steps, lat, lon]
        return a

    return _read_with_retry(_do_read)


def arco_read_var_hours(var: str, hours: List[int], g) -> np.ndarray:
    """
    Read one variable for specific hours from ARCO.
    Returns: [n_hours, 133, 149] on 0.25° grid (lat 5.5..38.5 asc, lon 64.5..101.5)
    """
    E0 = dt.datetime(1900, 1, 1)

    def _do_read():
        arrays = []
        for h in hours:
            x = np.asarray(g[var][h, ARCO_R0:ARCO_R1, ARCO_C0:ARCO_C1], dtype=np.float32)
            # ARCO lat is descending (90..-90), we need ascending (5.5..38.5)
            x = x[::-1]
            arrays.append(x)
        return np.stack(arrays)  # [n_hours, 133, 149]

    return _read_with_retry(_do_read)


def wb2_daily_block(block_days: List[dt.date], workers: int = 8) -> np.ndarray:
    """
    Download one block of days from WB2.
    Returns: [n_days, 6, 32, 36] in contract units and grid.
    """
    g = open_zarr_group(WB2_URL)
    n_days = len(block_days)
    out = np.zeros((n_days, NC, NLAT, NLON), dtype=np.float32)

    # Prepare jobs: (var_idx, var_name, block_days)
    jobs = [(c, var, block_days) for c, var in enumerate(WB2_VARS)]

    def process_job(args):
        c, var, blk = args
        a = wb2_read_var_chunk(var, blk, g)  # [n_steps, 33, 37]
        day_data = np.zeros((n_days, NLAT, NLON), dtype=np.float32)
        for j in range(n_days):
            s = a[j*4:(j+1)*4]  # 00,06,12,18 UTC
            if c == 1:  # tp: accumulations ending 06,12,18 and next 00
                day = a[j*4 + 1:j*4 + 5].sum(axis=0) * 1000.0  # m -> mm
            else:
                day = s.mean(axis=0)
            day_data[j] = half_degree_from_int(day)
        return c, day_data

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_job, job): job for job in jobs}
        for fut in as_completed(futures, timeout=300):  # 5 min timeout per variable
            job = futures[fut]
            try:
                c, day_data = fut.result(timeout=300)  # 5 min per future
                out[:, c] = day_data
            except TimeoutError:
                logger.error(f"  Worker timeout on {job[1]} after 300s")
                raise
            except Exception as e:
                logger.error(f"  Worker failed on {job[1]}: {type(e).__name__}: {e}")
                raise

    return out


def arco_daily(dates: List[dt.date], workers: int = 16) -> np.ndarray:
    """
    Download specific dates from ARCO.
    Returns: [n_days, 6, 32, 36] in contract units and grid.
    """
    g = open_zarr_group(ARCO_URL)
    n_days = len(dates)
    out = np.zeros((n_days, NC, NLAT, NLON), dtype=np.float32)

    jobs = []
    for di, d in enumerate(dates):
        base = int((dt.datetime.combine(d, dt.time()) - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
        for c, var in enumerate(ARCO_VARS):
            if c == 1:  # precipitation: all 24 hours
                hours = list(range(base + 1, base + 25))
            else:       # others: 00, 06, 12, 18 UTC
                hours = [base + h for h in (0, 6, 12, 18)]
            jobs.append((di, c, var, hours))

    def process_job(args):
        di, c, var, hours = args
        stack = arco_read_var_hours(var, hours, g)  # [n_hours, 133, 149]
        day = stack.sum(axis=0) * 1000.0 if c == 1 else stack.mean(axis=0)
        day_1deg = box1deg_from_quarter(day)       # [33, 37]
        day_hdeg = half_degree_from_int(day_1deg)  # [32, 36]
        return di, c, day_hdeg

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_job, job): job for job in jobs}
        for fut in as_completed(futures, timeout=300):  # 5 min timeout per variable
            job = futures[fut]
            try:
                di, c, day_hdeg = fut.result(timeout=300)  # 5 min per future
                out[di, c] = day_hdeg
            except TimeoutError:
                logger.error(f"  Worker timeout on date {job[0]} var {job[2]} after 300s")
                raise
            except Exception as e:
                logger.error(f"  Worker failed on date {job[0]} var {job[2]}: {type(e).__name__}: {e}")
                raise

    return out


def save_chunk(path: Path, data: np.ndarray, dates: List[dt.date], source: str):
    """Save chunk as compressed NPZ with metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    date_ints = np.array([int(f"{d:%Y%m%d}") for d in dates], dtype=np.int32)
    np.savez_compressed(
        path,
        data=data.astype(np.float32),
        dates=date_ints,
        lat=LAT.astype(np.float32),
        lon=LON.astype(np.float32),
        channels=np.array(CHANNELS, dtype=object),
        source=source,
        units="t2m K | tp mm/day | u10 m/s | v10 m/s | msl Pa | tcwv kg/m2"
    )
    logger.info(f"  Saved {path.name}: {data.shape} ({data.nbytes/1e6:.1f} MB)")


def load_chunk(path: Path) -> Tuple[np.ndarray, List[dt.date]]:
    """Load chunk from NPZ."""
    z = np.load(path, allow_pickle=True)
    data = z["data"]
    date_ints = z["dates"]
    dates = [dt.date(int(x)//10000, int(x)//100%100, int(x)%100) for x in date_ints]
    return data, dates


# =============================================================================
# MAIN COMMANDS
# =============================================================================
def cmd_test_wb2(args):
    """Test WB2 download with 10 days."""
    logger.info("=" * 60)
    logger.info("TEST: WB2 download (2000-01-01 to 2000-01-10)")
    logger.info("=" * 60)

    dates = [dt.date(2000, 1, 1) + dt.timedelta(days=i) for i in range(10)]
    t0 = time.time()
    data = wb2_daily_block(dates, workers=args.workers)
    elapsed = time.time() - t0

    logger.info(f"Downloaded in {elapsed:.1f}s")
    logger.info(f"Shape: {data.shape}")
    logger.info(f"Date range: {dates[0]} to {dates[-1]}")
    logger.info(f"Channels: {CHANNELS}")
    logger.info(f"Lat: {LAT[0]}..{LAT[-1]} ({NLAT} pts)")
    logger.info(f"Lon: {LON[0]}..{LON[-1]} ({NLON} pts)")
    logger.info(f"NaN count: {np.isnan(data).sum()}")
    logger.info(f"Inf count: {np.isinf(data).sum()}")
    for c, name in enumerate(CHANNELS):
        ch_data = data[:, c]
        logger.info(f"  {name}: min={ch_data.min():.3f}, max={ch_data.max():.3f}, mean={ch_data.mean():.3f}")

    # Save test chunk
    out_dir = Path(args.out_dir)
    out_path = out_dir / "test_wb2_20000101_20000110.npz"
    save_chunk(out_path, data, dates, "WB2")
    logger.info(f"Test chunk saved to {out_path}")


def cmd_test_arco(args):
    """Test ARCO download with 1 day (most recent available)."""
    logger.info("=" * 60)
    logger.info("TEST: ARCO download (single day)")
    logger.info("=" * 60)

    # Use a known available date (2023-01-15 is after WB2 ends)
    test_date = dt.date(2023, 1, 15)
    logger.info(f"Testing date: {test_date}")

    t0 = time.time()
    data = arco_daily([test_date], workers=args.workers)
    elapsed = time.time() - t0

    logger.info(f"Downloaded in {elapsed:.1f}s")
    logger.info(f"Shape: {data.shape}")
    logger.info(f"Date: {test_date}")
    logger.info(f"Channels: {CHANNELS}")
    logger.info(f"NaN count: {np.isnan(data).sum()}")
    logger.info(f"Inf count: {np.isinf(data).sum()}")
    for c, name in enumerate(CHANNELS):
        ch_data = data[0, c]
        logger.info(f"  {name}: min={ch_data.min():.3f}, max={ch_data.max():.3f}, mean={ch_data.mean():.3f}")

    # Save test chunk
    out_dir = Path(args.out_dir)
    out_path = out_dir / f"test_arco_{test_date:%Y%m%d}.npz"
    save_chunk(out_path, data, [test_date], "ARCO")
    logger.info(f"Test chunk saved to {out_path}")


def cmd_wb2(args):
    """Download WB2 data in chunks."""
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    out_dir = Path(args.out_dir)
    chunk_days = args.chunk_days
    workers = args.workers

    logger.info("=" * 60)
    logger.info(f"WB2 DOWNLOAD: {start} to {end} (chunk={chunk_days}d, workers={workers})")
    logger.info("=" * 60)

    total_days = (end - start).days + 1
    logger.info(f"Total days: {total_days}")

    cur = start
    chunk_idx = 0
    while cur <= end:
        nxt = min(end, cur + dt.timedelta(days=chunk_days - 1))
        chunk_dates = [cur + dt.timedelta(days=i) for i in range((nxt - cur).days + 1)]

        fname = f"wb2_{cur:%Y%m%d}_{nxt:%Y%m%d}.npz"
        fpath = out_dir / fname

        # Check if already downloaded and valid
        if fpath.exists():
            try:
                existing_data, existing_dates = load_chunk(fpath)
                if len(existing_dates) == len(chunk_dates) and existing_data.shape[0] == len(chunk_dates):
                    logger.info(f"  [{chunk_idx+1}] {cur}..{nxt} -> SKIP (cached, {existing_data.shape})")
                    cur = nxt + dt.timedelta(days=1)
                    chunk_idx += 1
                    continue
                else:
                    logger.warning(f"  [{chunk_idx+1}] {cur}..{nxt} -> CACHE INVALID, re-downloading")
                    fpath.unlink()
            except Exception as e:
                logger.warning(f"  [{chunk_idx+1}] {cur}..{nxt} -> CACHE CORRUPT ({e}), re-downloading")
                fpath.unlink()

        # Download with retries
        for attempt in range(4):
            try:
                t0 = time.time()
                data = wb2_daily_block(chunk_dates, workers=workers)
                elapsed = time.time() - t0

                # Validate
                if not np.isfinite(data).all():
                    raise ValueError("Non-finite values in downloaded data")
                if data.shape != (len(chunk_dates), NC, NLAT, NLON):
                    raise ValueError(f"Shape mismatch: {data.shape} vs expected {(len(chunk_dates), NC, NLAT, NLON)}")

                save_chunk(fpath, data, chunk_dates, "WB2")
                logger.info(f"  [{chunk_idx+1}] {cur}..{nxt} -> OK ({elapsed:.1f}s)")
                break
            except Exception as e:
                logger.error(f"  [{chunk_idx+1}] {cur}..{nxt} attempt {attempt+1}/4 failed: {type(e).__name__}: {e}")
                if attempt < 3:
                    time.sleep(10 * (attempt + 1))
                else:
                    raise SystemExit(f"Chunk {cur}..{nxt} failed after 4 attempts")

        cur = nxt + dt.timedelta(days=1)
        chunk_idx += 1

    logger.info("WB2 download complete.")


def cmd_arco(args):
    """Download ARCO data for date range."""
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    out_dir = Path(args.out_dir)
    workers = args.workers

    logger.info("=" * 60)
    logger.info(f"ARCO DOWNLOAD: {start} to {end} (workers={workers})")
    logger.info("=" * 60)

    dates = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    logger.info(f"Total days: {len(dates)}")

    # ARCO downloads per-day (or small batches) - we'll do weekly batches for efficiency
    batch_size = 7
    for i in range(0, len(dates), batch_size):
        batch_dates = dates[i:i+batch_size]
        cur = batch_dates[0]
        nxt = batch_dates[-1]

        fname = f"arco_{cur:%Y%m%d}_{nxt:%Y%m%d}.npz"
        fpath = out_dir / fname

        if fpath.exists():
            try:
                existing_data, existing_dates = load_chunk(fpath)
                if len(existing_dates) == len(batch_dates):
                    logger.info(f"  {cur}..{nxt} -> SKIP (cached)")
                    continue
            except Exception:
                fpath.unlink()

        for attempt in range(4):
            try:
                t0 = time.time()
                data = arco_daily(batch_dates, workers=workers)
                elapsed = time.time() - t0

                if not np.isfinite(data).all():
                    raise ValueError("Non-finite values in downloaded data")

                save_chunk(fpath, data, batch_dates, "ARCO")
                logger.info(f"  {cur}..{nxt} -> OK ({elapsed:.1f}s)")
                break
            except Exception as e:
                logger.error(f"  {cur}..{nxt} attempt {attempt+1}/4 failed: {type(e).__name__}: {e}")
                if attempt < 3:
                    time.sleep(10 * (attempt + 1))
                else:
                    raise SystemExit(f"Batch {cur}..{nxt} failed after 4 attempts")

    logger.info("ARCO download complete.")


def main():
    ap = argparse.ArgumentParser(description="Download ERA5 data for MonsoonVerse AI")
    ap.add_argument("--out-dir", default="data/chunks", help="Output directory for chunks")
    ap.add_argument("--workers", type=int, default=8, help="Parallel workers")

    sp = ap.add_subparsers(dest="cmd", required=True)

    # WB2 full download
    p_wb2 = sp.add_parser("wb2", help="Download WB2 (2000-01-01 to 2023-01-10)")
    p_wb2.add_argument("--start", default="2000-01-01")
    p_wb2.add_argument("--end", default="2023-01-10")
    p_wb2.add_argument("--chunk-days", type=int, default=120)

    # ARCO full download
    p_arco = sp.add_parser("arco", help="Download ARCO (2023-01-11 to latest)")
    p_arco.add_argument("--start", default="2023-01-11")
    p_arco.add_argument("--end", required=True, help="End date (latest available in ARCO)")

    # Test commands
    sp.add_parser("test-wb2", help="Test WB2 with 10 days (2000-01-01 to 2000-01-10)")
    sp.add_parser("test-arco", help="Test ARCO with 1 day (2023-01-15)")

    args = ap.parse_args()

    if args.cmd == "wb2":
        cmd_wb2(args)
    elif args.cmd == "arco":
        cmd_arco(args)
    elif args.cmd == "test-wb2":
        cmd_test_wb2(args)
    elif args.cmd == "test-arco":
        cmd_test_arco(args)


if __name__ == "__main__":
    main()
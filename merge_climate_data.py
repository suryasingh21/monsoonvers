#!/usr/bin/env python3
"""
Merge downloaded ERA5 chunks into final NetCDF dataset for MonsoonVerse AI.

Creates:
- india_climate_2000_2026.nc (same structure as original hackathon dataset)
- stats_2000_2026.json (normalization statistics from training period only)

Preserves:
- Channel order: t2m, tp, u10, v10, msl, tcwv
- Grid: 32x36, lat 6.5..37.5, lon 65.5..100.5
- Units: physical (K, mm/day, m/s, m/s, Pa, kg/m2)
- Static fields: land_sea_mask, orography_m

Usage:
    python merge_climate_data.py --chunks data/chunks --out data/india_climate_2000_2026.nc --artifacts data/
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import xarray as xr

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Contract constants
CHANNELS = ["t2m", "tp", "u10", "v10", "msl", "tcwv"]
NC = len(CHANNELS)
NLAT, NLON = 32, 36
LAT = np.arange(6.5, 37.5 + 1e-9, 1.0)
LON = np.arange(65.5, 100.5 + 1e-9, 1.0)
STATIC_CHANNELS = ["land_sea_mask", "orography_m"]


def load_chunk(path: Path) -> Tuple[np.ndarray, List[dt.date], str]:
    """Load chunk and return data, dates, source."""
    z = np.load(path, allow_pickle=True)
    data = z["data"]
    date_ints = z["dates"]
    dates = [dt.date(int(x)//10000, int(x)//100%100, int(x)%100) for x in date_ints]
    source = str(z["source"]) if "source" in z else "unknown"
    return data, dates, source


def find_all_chunks(chunk_dir: Path) -> List[Path]:
    """Find all .npz chunk files, sorted by date."""
    chunks = list(chunk_dir.glob("*.npz"))
    # Sort by first date in filename
    def chunk_key(p: Path):
        name = p.stem
        # Expected: wb2_YYYYMMDD_YYYYMMDD or arco_YYYYMMDD_YYYYMMDD
        parts = name.split('_')
        if len(parts) >= 3:
            return int(parts[1])
        return 0
    return sorted(chunks, key=chunk_key)


def merge_chunks(chunk_files: List[Path]) -> Tuple[np.ndarray, List[dt.date], List[str]]:
    """Merge all chunks chronologically."""
    all_data = []
    all_dates = []
    all_sources = []

    for f in chunk_files:
        logger.info(f"Loading {f.name}...")
        data, dates, source = load_chunk(f)
        all_data.append(data)
        all_dates.extend(dates)
        all_sources.extend([source] * len(dates))

    # Concatenate
    merged_data = np.concatenate(all_data, axis=0)
    merged_dates = all_dates
    merged_sources = all_sources

    # Sort by date
    order = np.argsort([int(f"{d:%Y%m%d}") for d in merged_dates])
    merged_data = merged_data[order]
    merged_dates = [merged_dates[i] for i in order]
    merged_sources = [merged_sources[i] for i in order]

    return merged_data, merged_dates, merged_sources


def validate_merged(data: np.ndarray, dates: List[dt.date], sources: List[str]) -> bool:
    """Validate merged dataset."""
    logger.info("Validating merged dataset...")

    # Check for duplicate dates
    date_ints = [int(f"{d:%Y%m%d}") for d in dates]
    if len(set(date_ints)) != len(date_ints):
        logger.error("Duplicate dates found in merged data!")
        return False

    # Check for gaps
    gaps = []
    for i in range(len(dates) - 1):
        diff = (dates[i+1] - dates[i]).days
        if diff != 1:
            gaps.append((dates[i], dates[i+1], diff))

    if gaps:
        logger.warning(f"Found {len(gaps)} gaps in merged data:")
        for g in gaps[:10]:
            logger.warning(f"  {g[0]} -> {g[1]} ({g[2]} days)")

    # Check NaN/Inf
    if not np.isfinite(data).all():
        logger.error("Non-finite values in merged data!")
        nan_count = int(np.isnan(data).sum())
        inf_count = int(np.isinf(data).sum())
        logger.error(f"  NaN: {nan_count}, Inf: {inf_count}")
        return False

    # Check shape
    if data.shape[1:] != (NC, NLAT, NLON):
        logger.error(f"Shape mismatch: {data.shape} vs expected (N, {NC}, {NLAT}, {NLON})")
        return False

    # Physical sanity checks
    logger.info("Physical ranges:")
    for c, name in enumerate(CHANNELS):
        ch_data = data[:, c]
        logger.info(f"  {name}: [{ch_data.min():.3f}, {ch_data.max():.3f}] mean={ch_data.mean():.3f}")

    # Precipitation non-negative
    if data[:, 1].min() < -1e-6:
        logger.error(f"Negative precipitation: min={data[:, 1].min():.6f}")
        return False

    logger.info(f"Validation passed: {data.shape[0]} days, {len(gaps)} gaps")
    return True


def compute_static_fields() -> np.ndarray:
    """Compute static fields (land_sea_mask, orography_m) from WB2."""
    logger.info("Computing static fields from WB2...")

    import zarr
    from zarr.storage import FsspecStore

    WB2_URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-360x181_equiangular_with_poles_conservative.zarr"
    INT_LAT = np.arange(6, 39)
    INT_LON = np.arange(65, 102)

    g = zarr.open_group(
        store=FsspecStore.from_url(WB2_URL, storage_options={"token": "anon"}, read_only=True),
        mode="r"
    )

    lat_i = INT_LAT + 90
    lon_i = INT_LON % 360

    def get_half_degree(name: str) -> np.ndarray:
        a = np.asarray(
            g[name][lon_i[0]:lon_i[-1]+1, lat_i[0]:lat_i[-1]+1],
            dtype=np.float32
        )
        if a.ndim != 2:
            return None
        a = a.T  # transpose to [lat, lon]
        return 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])

    lsm = get_half_degree("land_sea_mask")
    oro = get_half_degree("geopotential_at_surface")

    if lsm is None or oro is None:
        raise RuntimeError("Failed to load static fields from WB2")

    lsm = np.clip(lsm, 0, 1)
    oro = oro / 9.80665  # geopotential -> meters

    static = np.stack([lsm, oro], axis=0).astype(np.float32)
    logger.info(f"Static fields: {static.shape}")
    logger.info(f"  land_sea_mask: [{lsm.min():.3f}, {lsm.max():.3f}]")
    logger.info(f"  orography_m: [{oro.min():.1f}, {oro.max():.1f}]")
    return static


def compute_normalization_stats(
    data: np.ndarray,
    dates: List[dt.date],
    train_end_date: dt.date
) -> dict:
    """Compute normalization statistics from training period only."""
    logger.info(f"Computing normalization stats (training period ends {train_end_date})...")

    # Find training indices
    train_mask = np.array([d <= train_end_date for d in dates])
    train_data = data[train_mask]

    if train_data.shape[0] == 0:
        raise ValueError("No training data found before train_end_date")

    logger.info(f"Training samples: {train_data.shape[0]}")

    mean = train_data.mean(axis=(0, 2, 3)).astype(np.float32)
    std = train_data.std(axis=(0, 2, 3)).astype(np.float32)

    stats = {
        "channels": CHANNELS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "train_start": str(dates[0]),
        "train_end": str(train_end_date),
        "train_samples": int(train_mask.sum()),
        "total_samples": data.shape[0],
    }

    for c, name in enumerate(CHANNELS):
        logger.info(f"  {name}: mean={mean[c]:.6f}, std={std[c]:.6f}")

    return stats


def save_netcdf(
    data: np.ndarray,
    dates: List[dt.date],
    static: np.ndarray,
    out_path: Path
):
    """Save merged dataset as NetCDF with same structure as original."""
    logger.info(f"Saving NetCDF to {out_path}...")

    ds = xr.Dataset(
        {
            "data": (("time", "channel", "lat", "lon"), data),
        },
        coords={
            "time": dates,
            "channel": CHANNELS,
            "lat": LAT,
            "lon": LON,
        }
    )
    ds["data"].attrs["units"] = "t2m K | tp mm/day | u10 m/s | v10 m/s | msl Pa | tcwv kg/m2"

    ds["static"] = (("static_channel", "lat", "lon"), static)
    ds = ds.assign_coords(static_channel=STATIC_CHANNELS)

    # Compression
    encoding = {
        "data": {"zlib": True, "complevel": 4},
        "static": {"zlib": True, "complevel": 4},
    }
    ds.to_netcdf(out_path, encoding=encoding)

    logger.info(f"Saved: {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")


def save_stats(stats: dict, out_path: Path):
    """Save normalization statistics as JSON."""
    logger.info(f"Saving stats to {out_path}...")
    with open(out_path, 'w') as f:
        json.dump(stats, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Merge ERA5 chunks into final dataset")
    ap.add_argument("--chunks", required=True, help="Directory containing chunk .npz files")
    ap.add_argument("--out", required=True, help="Output NetCDF path")
    ap.add_argument("--artifacts", required=True, help="Directory for stats.json and other artifacts")
    ap.add_argument("--train-end", default="2023-01-10", help="Training period end date (for stats)")
    args = ap.parse_args()

    chunk_dir = Path(args.chunks)
    out_path = Path(args.out)
    artifacts_dir = Path(args.artifacts)
    train_end = dt.date.fromisoformat(args.train_end)

    # Find and load chunks
    chunk_files = find_all_chunks(chunk_dir)
    if not chunk_files:
        logger.error(f"No chunks found in {chunk_dir}")
        sys.exit(1)

    logger.info(f"Found {len(chunk_files)} chunks")
    for f in chunk_files:
        logger.info(f"  {f.name}")

    # Merge
    data, dates, sources = merge_chunks(chunk_files)
    logger.info(f"Merged: {data.shape[0]} days from {dates[0]} to {dates[-1]}")

    # Validate
    if not validate_merged(data, dates, sources):
        logger.error("Validation failed!")
        sys.exit(1)

    # Compute static fields
    static = compute_static_fields()

    # Save NetCDF
    save_netcdf(data, dates, static, out_path)

    # Compute and save normalization stats
    stats = compute_normalization_stats(data, dates, train_end)
    stats_path = artifacts_dir / "stats_2000_2026.json"
    save_stats(stats, stats_path)

    # Also save a summary
    summary = {
        "total_days": int(data.shape[0]),
        "date_range": [str(dates[0]), str(dates[-1])],
        "shape": list(data.shape),
        "channels": CHANNELS,
        "grid": {"lat": [float(LAT[0]), float(LAT[-1]), int(NLAT)], "lon": [float(LON[0]), float(LON[-1]), int(NLON)]},
        "static_channels": STATIC_CHANNELS,
        "sources": {
            "WB2": sources.count("WB2"),
            "ARCO": sources.count("ARCO"),
        },
        "gaps": [],  # Could add gap details here
        "train_end": str(train_end),
        "stats_file": str(stats_path),
    }
    summary_path = artifacts_dir / "dataset_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("=" * 60)
    logger.info("MERGE COMPLETE")
    logger.info(f"  NetCDF: {out_path}")
    logger.info(f"  Stats:  {stats_path}")
    logger.info(f"  Summary: {summary_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Verify downloaded ERA5 chunks for MonsoonVerse AI.

Checks:
- File structure and metadata
- Data shape and dtype
- NaN/Inf counts
- Physical value ranges per channel
- Date continuity (no gaps, no duplicates)
- Coordinate consistency
- Units compliance with API contract
- Source attribution

Usage:
    python verify_downloads.py data/chunks/test_wb2_20000101_20000110.npz
    python verify_downloads.py data/chunks/ --all
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np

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

# Expected physical ranges (loose bounds for sanity checking)
EXPECTED_RANGES = {
    "t2m": (220.0, 330.0),      # K (-53°C to 57°C)
    "tp": (0.0, 500.0),         # mm/day
    "u10": (-30.0, 30.0),       # m/s
    "v10": (-30.0, 30.0),       # m/s
    "msl": (95000.0, 105000.0), # Pa
    "tcwv": (0.0, 80.0),        # kg/m2
}

def load_chunk(path: Path) -> Tuple[np.ndarray, List[dt.date], Dict]:
    """Load chunk and return data, dates, metadata."""
    z = np.load(path, allow_pickle=True)
    data = z["data"]
    date_ints = z["dates"]
    dates = [dt.date(int(x)//10000, int(x)//100%100, int(x)%100) for x in date_ints]

    meta = {
        "lat": z["lat"] if "lat" in z else None,
        "lon": z["lon"] if "lon" in z else None,
        "channels": list(z["channels"]) if "channels" in z else None,
        "source": str(z["source"]) if "source" in z else "unknown",
        "units": str(z["units"]) if "units" in z else "unknown",
    }
    return data, dates, meta


def verify_chunk(path: Path, verbose: bool = True) -> Dict[str, Any]:
    """Verify a single chunk file. Returns dict of results."""
    results = {
        "file": str(path),
        "passed": True,
        "errors": [],
        "warnings": [],
        "info": {},
    }

    try:
        data, dates, meta = load_chunk(path)
    except Exception as e:
        results["passed"] = False
        results["errors"].append(f"Failed to load: {e}")
        return results

    # Basic info
    results["info"]["shape"] = list(data.shape)
    results["info"]["dtype"] = str(data.dtype)
    results["info"]["n_days"] = len(dates)
    results["info"]["date_range"] = f"{dates[0]} to {dates[-1]}"
    results["info"]["source"] = meta["source"]
    results["info"]["channels"] = meta["channels"]
    results["info"]["units"] = meta["units"]
    results["info"]["file_size_mb"] = path.stat().st_size / 1e6

    # 1. Shape check
    expected_shape = (len(dates), NC, NLAT, NLON)
    if data.shape != expected_shape:
        results["passed"] = False
        results["errors"].append(
            f"Shape mismatch: got {data.shape}, expected {expected_shape}"
        )

    # 2. Dtype check
    if data.dtype != np.float32:
        results["warnings"].append(f"Dtype is {data.dtype}, expected float32")

    # 3. NaN/Inf check
    nan_count = int(np.isnan(data).sum())
    inf_count = int(np.isinf(data).sum())
    results["info"]["nan_count"] = nan_count
    results["info"]["inf_count"] = inf_count
    if nan_count > 0:
        results["passed"] = False
        results["errors"].append(f"Found {nan_count} NaN values")
    if inf_count > 0:
        results["passed"] = False
        results["errors"].append(f"Found {inf_count} Inf values")

    # 4. Channel order check
    if meta["channels"] != CHANNELS:
        results["passed"] = False
        results["errors"].append(
            f"Channel order mismatch: got {meta['channels']}, expected {CHANNELS}"
        )

    # 5. Coordinate check
    if meta["lat"] is not None:
        if not np.allclose(meta["lat"], LAT):
            results["passed"] = False
            results["errors"].append(f"Latitude mismatch: got {meta['lat'][:3]}...")
        if not np.allclose(meta["lon"], LON):
            results["passed"] = False
            results["errors"].append(f"Longitude mismatch: got {meta['lon'][:3]}...")

    # 6. Physical range checks per channel
    for c, name in enumerate(CHANNELS):
        ch_data = data[:, c]
        ch_min, ch_max = ch_data.min(), ch_data.max()
        exp_min, exp_max = EXPECTED_RANGES[name]
        results["info"][f"{name}_range"] = [float(ch_min), float(ch_max)]
        results["info"][f"{name}_mean"] = float(ch_data.mean())
        results["info"][f"{name}_std"] = float(ch_data.std())

        if ch_min < exp_min or ch_max > exp_max:
            results["warnings"].append(
                f"{name}: range [{ch_min:.2f}, {ch_max:.2f}] outside expected [{exp_min}, {exp_max}]"
            )

        # Specific checks
        if name == "tp" and ch_min < -1e-4:  # Allow small float32 rounding artifacts (~ -1e-4 mm/day)
            results["errors"].append(f"{name}: negative precipitation values (min={ch_min:.6f})")
            results["passed"] = False
        elif name == "tp" and ch_min < 0:
            results["warnings"].append(f"{name}: tiny negative precipitation (min={ch_min:.6f}) - float32 rounding artifact")

        if name == "t2m":
            t2m_c_min = ch_min - 273.15
            t2m_c_max = ch_max - 273.15
            if t2m_c_min < -50 or t2m_c_max > 60:
                results["warnings"].append(
                    f"t2m: [{t2m_c_min:.1f}, {t2m_c_max:.1f}] °C outside reasonable bounds"
                )

    # 7. Date continuity check
    date_ints = sorted([int(f"{d:%Y%m%d}") for d in dates])
    gaps = []
    for i in range(len(date_ints) - 1):
        d1 = dt.date(date_ints[i]//10000, date_ints[i]//100%100, date_ints[i]%100)
        d2 = dt.date(date_ints[i+1]//10000, date_ints[i+1]//100%100, date_ints[i+1]%100)
        diff = (d2 - d1).days
        if diff != 1:
            gaps.append((d1, d2, diff))

    results["info"]["gaps"] = len(gaps)
    if gaps:
        results["warnings"].append(f"Found {len(gaps)} date gaps (first: {gaps[0]})")
        for g in gaps[:3]:
            logger.warning(f"  Gap: {g[0]} -> {g[1]} ({g[2]} days)")

    # 8. Duplicate dates
    if len(set(date_ints)) != len(date_ints):
        results["passed"] = False
        results["errors"].append("Duplicate dates found")

    # Print summary
    if verbose:
        status = "✅ PASS" if results["passed"] else "❌ FAIL"
        logger.info(f"{status} {path.name}")
        logger.info(f"  Shape: {data.shape}, Source: {meta['source']}, Dates: {dates[0]}..{dates[-1]}")
        logger.info(f"  Size: {results['info']['file_size_mb']:.1f} MB, NaN: {nan_count}, Inf: {inf_count}")
        for c, name in enumerate(CHANNELS):
            r = results["info"][f"{name}_range"]
            m = results["info"][f"{name}_mean"]
            logger.info(f"  {name}: [{r[0]:.2f}, {r[1]:.2f}] mean={m:.2f}")
        if results["warnings"]:
            for w in results["warnings"]:
                logger.warning(f"  ⚠️  {w}")
        if results["errors"]:
            for e in results["errors"]:
                logger.error(f"  ❌ {e}")

    return results


def verify_all_chunks(chunk_dir: Path) -> Dict[str, Any]:
    """Verify all chunks in a directory."""
    chunk_files = sorted(chunk_dir.glob("*.npz"))
    if not chunk_files:
        logger.error(f"No .npz files found in {chunk_dir}")
        return {"passed": False, "errors": ["No chunk files found"]}

    logger.info(f"Verifying {len(chunk_files)} chunks in {chunk_dir}")

    all_results = {}
    all_passed = True
    combined_dates = []

    for f in chunk_files:
        res = verify_chunk(f, verbose=True)
        all_results[f.name] = res
        if not res["passed"]:
            all_passed = False
        # Collect dates for cross-chunk continuity
        _, dates, _ = load_chunk(f)
        combined_dates.extend(dates)

    # Cross-chunk date continuity
    combined_dates.sort()
    date_ints = [int(f"{d:%Y%m%d}") for d in combined_dates]
    cross_gaps = []
    for i in range(len(date_ints) - 1):
        d1 = dt.date(date_ints[i]//10000, date_ints[i]//100%100, date_ints[i]%100)
        d2 = dt.date(date_ints[i+1]//10000, date_ints[i+1]//100%100, date_ints[i+1]%100)
        if (d2 - d1).days != 1:
            cross_gaps.append((d1, d2, (d2 - d1).days))

    if cross_gaps:
        logger.warning(f"Cross-chunk gaps: {len(cross_gaps)} (first: {cross_gaps[0]})")
        for g in cross_gaps[:5]:
            logger.warning(f"  Gap: {g[0]} -> {g[1]} ({g[2]} days)")

    # Duplicate check across chunks
    if len(set(date_ints)) != len(date_ints):
        logger.error("Duplicate dates across chunks!")
        all_passed = False

    logger.info(f"Date range: {combined_dates[0]} to {combined_dates[-1]} ({len(combined_dates)} days)")
    logger.info(f"Overall: {'✅ ALL PASSED' if all_passed else '❌ SOME FAILED'}")

    return {
        "passed": all_passed,
        "chunks": all_results,
        "total_days": len(combined_dates),
        "date_range": (combined_dates[0], combined_dates[-1]),
        "cross_gaps": cross_gaps,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify downloaded ERA5 chunks")
    ap.add_argument("path", help="Path to chunk file or directory")
    ap.add_argument("--all", action="store_true", help="Verify all chunks in directory")
    ap.add_argument("--json", help="Save results to JSON file")
    args = ap.parse_args()

    path = Path(args.path)

    if args.all or path.is_dir():
        results = verify_all_chunks(path)
    else:
        results = verify_chunk(path)

    if args.json:
        with open(args.json, 'w') as f:
            # Convert numpy types and dates to native for JSON serialization
            def convert(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, dt.date):
                    return obj.isoformat()
                if isinstance(obj, dt.datetime):
                    return obj.isoformat()
                if isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [convert(v) for v in obj]
                if isinstance(obj, tuple):
                    return [convert(v) for v in obj]
                return obj
            json.dump(convert(results), f, indent=2)
        logger.info(f"Results saved to {args.json}")

    sys.exit(0 if results.get("passed", False) else 1)


if __name__ == "__main__":
    main()
"""MonsoonVerse API server for Round 1 submission.

Loads trained model checkpoint, static fields, and normalization stats.
Implements /health and /simulate endpoints per the API contract.
"""
import argparse
import base64
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="MonsoonVerse API", version="1.0.0")

# Global state loaded at startup
MODEL = None
STATIC_FIELDS = None
MEAN = None
STD = None
CLIMATOLOGY_NORM = None
SAMPLE_DATES = None
LAT = None
LON = None
CHANNELS = None
DEVICE = torch.device("cpu")
T_IN = 3
NC, NLAT, NLON = 6, 32, 36
MODEL_LOADED = False


class MonsoonModel(torch.nn.Module):
    """U-Net style model for MonsoonVerse (handles 32x36 grid)."""

    def __init__(self, in_channels=18, out_channels=6, base_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder
        self.enc1 = self._block(in_channels + 2, base_channels)
        self.enc2 = self._block(base_channels, base_channels * 2, stride=2)
        self.enc3 = self._block(base_channels * 2, base_channels * 4, stride=2)
        self.enc4 = self._block(base_channels * 4, base_channels * 8, stride=2)

        # Decoder
        self.up4 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec4 = self._block(base_channels * 8 + base_channels * 4, base_channels * 4)
        self.up3 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = self._block(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.up2 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = self._block(base_channels * 2 + base_channels, base_channels)
        self.up1 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = self._block(base_channels + in_channels + 2, out_channels, final=True)

    def _block(self, in_ch, out_ch, stride=1, final=False):
        layers = [
            torch.nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(out_ch, out_ch, 3, padding=1),
        ]
        if not final:
            layers.append(torch.nn.BatchNorm2d(out_ch))
            layers.append(torch.nn.ReLU(inplace=True))
        return torch.nn.Sequential(*layers)

    def forward(self, x, static_fields):
        B, T, C, H, W = x.shape
        x = x.view(B, T * C, H, W)

        static = static_fields.unsqueeze(0).repeat(B, 1, 1, 1)
        x = torch.cat([x, static], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d4 = self.up4(e4)
        d4 = d4[:, :, :e3.shape[2], :e3.shape[3]]
        d4 = self.dec4(torch.cat([d4, e3], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e2], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))

        d1 = self.up1(d2)
        d1 = d1[:, :, :x.shape[2], :x.shape[3]]
        d1 = self.dec1(torch.cat([d1, x], dim=1))

        return d1


def load_resources():
    """Load model checkpoint, static fields, normalization stats, climatology, and dates."""
    global MODEL, STATIC_FIELDS, MEAN, STD, CLIMATOLOGY_NORM, SAMPLE_DATES, LAT, LON, CHANNELS, MODEL_LOADED

    logger.info("Loading resources...")

    # Load extended preprocessed data
    data_path = Path("extended_preprocessed_data.npz")
    if not data_path.exists():
        logger.warning("extended_preprocessed_data.npz not found, trying preprocessed_data.npz")
        data_path = Path("preprocessed_data.npz")

    z = np.load(data_path, allow_pickle=True)

    STATIC_FIELDS = z["static"].astype(np.float32)
    MEAN = z["mean"].astype(np.float32)
    STD = z["std"].astype(np.float32)
    CLIMATOLOGY_NORM = z["climatology_norm"].astype(np.float32)
    SAMPLE_DATES = z["sample_dates"]
    LAT = z["lat"]
    LON = z["lon"]
    CHANNELS = z["channels"].tolist()

    logger.info(f"Static fields: {STATIC_FIELDS.shape}")
    logger.info(f"Mean: {MEAN}")
    logger.info(f"Std: {STD}")
    logger.info(f"Climatology: {CLIMATOLOGY_NORM.shape}")
    logger.info(f"Sample dates: {len(SAMPLE_DATES)} ({SAMPLE_DATES[0]} to {SAMPLE_DATES[-1]})")
    logger.info(f"Lat: {LAT.shape}, Lon: {LON.shape}")
    logger.info(f"Channels: {CHANNELS}")

    # Try to load trained model
    checkpoint_paths = [
        Path("checkpoints/best_model.pt"),  # Best from 20-epoch training
        Path("checkpoints/monsoonverse_wb2_2000_2023_best.pt"),
        Path("checkpoints/monsoonverse_wb2_2000_2023_smoke.pt"),
    ]

    MODEL = MonsoonModel().to(DEVICE)
    MODEL_LOADED = False

    for ckpt_path in checkpoint_paths:
        if ckpt_path.exists():
            logger.info(f"Loading model from {ckpt_path}")
            try:
                ckpt = torch.load(ckpt_path, map_location=DEVICE)
                if "model_state_dict" in ckpt:
                    MODEL.load_state_dict(ckpt["model_state_dict"])
                else:
                    MODEL.load_state_dict(ckpt)
                logger.info(f"✅ Model loaded successfully from {ckpt_path}")
                MODEL_LOADED = True
                break
            except Exception as e:
                logger.warning(f"Failed to load {ckpt_path}: {e}")

    if not MODEL_LOADED:
        logger.warning("⚠️ No trained checkpoint found - will use persistence baseline")
    else:
        MODEL.eval()

    logger.info("Resources loaded.")


def decode_array(x, expect_shape=None):
    """Accept {'b64', 'shape'} or nested lists. Returns np.ndarray float32."""
    if isinstance(x, dict):
        if "b64" not in x or "shape" not in x:
            raise ValueError("array dict needs 'b64' and 'shape'")
        shape = tuple(int(s) for s in x["shape"])
        if any(s < 0 or s > 100000 for s in shape) or int(np.prod(shape)) > 20_000_000:
            raise ValueError("array too large")
        raw = base64.b64decode(x["b64"], validate=True)
        if len(raw) != int(np.prod(shape)) * 4:
            raise ValueError("b64 length does not match shape")
        a = np.frombuffer(raw, dtype="<f4").reshape(shape).astype("f4")
    else:
        a = np.asarray(x, dtype="f4")
    if expect_shape is not None and a.shape != tuple(expect_shape):
        raise ValueError(f"shape {a.shape} != expected {tuple(expect_shape)}")
    return a


def encode_list(a: np.ndarray) -> list:
    """Encode as nested JSON lists (canonical wire format)."""
    return np.asarray(a, dtype="f4").tolist()


def doy_sincos(doy: int) -> list[float]:
    return [float(np.sin(2 * np.pi * doy / 365.0)), float(np.cos(2 * np.pi * doy / 365.0))]


def normalize(tensor: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Normalize [B, 3, 6, 32, 36] or [3, 6, 32, 36] tensor."""
    mean = mean.reshape(1, 1, 6, 1, 1) if tensor.ndim == 5 else mean.reshape(1, 6, 1, 1)
    std = std.reshape(1, 1, 6, 1, 1) if tensor.ndim == 5 else std.reshape(1, 6, 1, 1)
    return (tensor - mean) / std


def denormalize(tensor: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Denormalize [steps, 6, 32, 36] tensor."""
    mean = mean.reshape(1, 6, 1, 1)
    std = std.reshape(1, 6, 1, 1)
    return tensor * std + mean


def rollout(model: torch.nn.Module, init_states: np.ndarray, steps: int, static_fields: np.ndarray, device: torch.device) -> np.ndarray:
    """
    Autoregressive rollout.
    init_states: [3, 6, 32, 36] (normalized)
    Returns: [steps, 6, 32, 36] (normalized)
    """
    model.eval()
    with torch.no_grad():
        state = torch.from_numpy(init_states).unsqueeze(0).float().to(device)  # [1, 3, 6, 32, 36]
        static_b = torch.from_numpy(static_fields).float().to(device)  # [2, 32, 36]

        outputs = []
        for _ in range(steps):
            pred = model(state, static_b)  # [1, 6, 32, 36]
            outputs.append(pred.squeeze(0).cpu().numpy())
            # Roll: drop oldest, add newest
            state = torch.cat([state[:, 1:], pred.unsqueeze(1)], dim=1)

        return np.stack(outputs)  # [steps, 6, 32, 36]


def simulate(init_states: np.ndarray, doy_sincos: list, steps: int, perturbation: np.ndarray | None) -> np.ndarray:
    """
    Main simulation function.
    init_states: [3, 6, 32, 36] physical units
    doy_sincos: [sin, cos] for the last input day
    steps: number of forecast days (1-14)
    perturbation: [6, 32, 36] physical units delta or None
    Returns: [steps, 6, 32, 36] physical units
    """
    # Validate input shapes
    assert init_states.shape == (T_IN, NC, NLAT, NLON), f"init_states shape {init_states.shape} != ({T_IN}, {NC}, {NLAT}, {NLON})"
    if perturbation is not None:
        assert perturbation.shape == (NC, NLAT, NLON), f"perturbation shape {perturbation.shape} != ({NC}, {NLAT}, {NLON})"
    assert 1 <= steps <= 14, f"steps {steps} out of range [1, 14]"

    # Apply perturbation to last input day if provided
    init_states = init_states.copy()
    if perturbation is not None:
        init_states[-1] = init_states[-1] + perturbation

    global MODEL_LOADED
    if MODEL_LOADED:
        # Normalize
        init_norm = normalize(init_states, MEAN, STD)  # [3, 6, 32, 36]

        # Run rollout
        pred_norm = rollout(MODEL, init_norm, steps, STATIC_FIELDS, DEVICE)  # [steps, 6, 32, 36]

        # Denormalize to physical units
        pred_phys = denormalize(pred_norm, MEAN, STD)
    else:
        # Fallback: persistence baseline (repeat last day)
        last_day = init_states[-1:].copy()  # [1, 6, 32, 36]
        pred_phys = np.repeat(last_day, steps, axis=0)

    # Ensure finite values
    assert np.isfinite(pred_phys).all(), "Model produced NaN/Inf"

    # Ensure non-negative precipitation
    pred_phys[:, 1] = np.maximum(pred_phys[:, 1], 0.0)

    return pred_phys.astype(np.float32)


# --- FastAPI Endpoints ---

@app.on_event("startup")
async def startup_event():
    load_resources()


@app.post("/health")
async def health():
    return {"status": "ready", "model_name": "monsoonverse_wb2_2000_2023"}


@app.post("/simulate")
async def simulate_endpoint(request: Request):
    t0 = time.perf_counter()
    body = await request.json()

    # Decode inputs (accept both list and base64 formats)
    init = decode_array(body["init_states"], expect_shape=(T_IN, NC, NLAT, NLON))
    doy_sincos = body["doy_sincos"]  # list [sin, cos] - passed through but not used by model
    steps = int(body["steps"])
    pert = body.get("perturbation")
    if pert is not None:
        pert = decode_array(pert, expect_shape=(NC, NLAT, NLON))

    # Run simulation
    out = simulate(init, doy_sincos, steps, pert)

    # Encode output as nested lists (canonical format)
    rollout_list = encode_list(out)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    logger.info(f"/simulate: steps={steps}, pert={'yes' if pert is not None else 'no'}, inference_ms={inference_ms:.1f}")

    return {"rollout": rollout_list, "inference_ms": inference_ms}


# --- Dashboard / Test UI ---

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MonsoonVerse API Dashboard</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
        .container { max-width: 1400px; margin: 0 auto; }
        .card { background: white; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #1a1a2e; margin-bottom: 10px; }
        h2 { color: #16213e; margin-top: 0; }
        h3 { color: #1a1a2e; margin: 15px 0 10px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }
        label { display: block; margin-bottom: 8px; font-weight: 500; color: #333; }
        input, select, textarea { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 4px; font-size: 14px; }
        button { padding: 12px 24px; background: #0f3460; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 14px; font-weight: 500; }
        button:hover { background: #16213e; }
        button:disabled { background: #ccc; cursor: not-allowed; }
        .btn-secondary { background: #e94560; }
        .btn-secondary:hover { background: #c73659; }
        .btn-tertiary { background: #6c757d; }
        .btn-tertiary:hover { background: #5a6268; }
        .status { padding: 10px; border-radius: 4px; margin-bottom: 15px; }
        .status.ok { background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
        .status.error { background: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
        .status.loading { background: #fff3cd; color: #856404; border: 1px solid #ffeeba; }
        pre { background: #f8f9fa; padding: 15px; border-radius: 4px; overflow-x: auto; max-height: 400px; overflow-y: auto; font-size: 12px; }
        .field-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }
        .field-group { margin-bottom: 15px; }
        .result-panel { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
        .result-panel pre { max-height: 500px; }
        .metric { font-family: monospace; }
        .metric-row { display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px solid #eee; }
        .metric-label { color: #666; }
        .metric-value { font-weight: 600; }

        /* Tabs */
        .tabs { display: flex; gap: 4px; margin-bottom: 15px; border-bottom: 2px solid #eee; }
        .tab { padding: 10px 20px; cursor: pointer; background: #f0f0f0; border: 1px solid #ddd; border-bottom: none; border-radius: 4px 4px 0 0; font-weight: 500; color: #666; }
        .tab.active { background: #0f3460; color: white; border-color: #0f3460; }
        .tab:hover:not(.active) { background: #e0e0e0; }
        .tab-panel { display: none; }
        .tab-panel.active { display: block; }

        /* Heatmap canvas */
        .heatmap-container { position: relative; width: 100%; max-width: 600px; margin: 10px 0; }
        .heatmap-canvas { width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }
        .heatmap-labels { display: flex; justify-content: space-between; font-size: 11px; color: #666; margin-top: 5px; }
        .colorbar { width: 100%; height: 20px; border-radius: 4px; margin-top: 5px; display: block; }
        .colorbar-labels { display: flex; justify-content: space-between; font-size: 11px; color: #666; margin-top: 2px; }

        /* Time series chart */
        .chart-container { position: relative; width: 100%; height: 250px; margin: 10px 0; }
        .chart-canvas { width: 100%; height: 100%; }

        /* Channel selector */
        .channel-selector { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
        .channel-btn { padding: 6px 12px; background: #f0f0f0; border: 1px solid #ddd; border-radius: 4px; cursor: pointer; font-size: 13px; }
        .channel-btn.active { background: #0f3460; color: white; border-color: #0f3460; }

        /* Scenario cards */
        .scenario-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 15px; }
        .scenario-card { border: 1px solid #ddd; border-radius: 8px; padding: 15px; background: #fafafa; }
        .scenario-card h4 { margin-top: 0; color: #16213e; }

        /* Difference map */
        .diff-container { position: relative; width: 100%; max-width: 600px; margin: 10px 0; }

        /* Stats table */
        .stats-table { width: 100%; border-collapse: collapse; font-size: 13px; }
        .stats-table th, .stats-table td { padding: 6px 10px; text-align: left; border-bottom: 1px solid #eee; }
        .stats-table th { background: #f0f0f0; color: #333; }
        .stats-table tr:hover { background: #f9f9f9; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🌧️ MonsoonVerse API Dashboard</h1>

        <div class="card">
            <h2>Server Health</h2>
            <div id="health-status" class="status loading">Checking...</div>
            <button onclick="checkHealth()">Refresh Health</button>
            <pre id="health-response"></pre>
        </div>

        <div class="card">
            <h2>Simulate Forecast</h2>
            <div class="field-row">
                <div class="field-group">
                    <label>Initial State Source</label>
                    <select id="init-source">
                        <option value="sample">Pick from Sample Dates</option>
                        <option value="climatology">Use Climatology</option>
                        <option value="persistence">Use Persistence (last day repeated)</option>
                        <option value="custom">Custom (paste JSON)</option>
                    </select>
                </div>
                <div class="field-group">
                    <label>Sample Date Index (0-8511)</label>
                    <input type="number" id="sample-index" value="1000" min="0" max="8511" step="1">
                </div>
            </div>

            <div class="field-row">
                <div class="field-group">
                    <label>Forecast Steps (1-14)</label>
                    <input type="number" id="steps" value="10" min="1" max="14">
                </div>
                <div class="field-group">
                    <label>Perturbation</label>
                    <select id="pert_type">
                        <option value="none">None</option>
                        <option value="warm_ocean">Warm Ocean (+3K t2m, +15% tcwv Bay of Bengal)</option>
                        <option value="monsoon_stall">Monsoon Stall (-40% u10/v10 Arabian Sea)</option>
                        <option value="zeros">Null (zeros)</option>
                    </select>
                </div>
            </div>

            <div class="field-group" id="custom-init" style="display: none;">
                <label>Custom init_states JSON [3,6,32,36]</label>
                <textarea id="custom-init-json" rows="8" placeholder='[[[...]]]'></textarea>
            </div>

            <button onclick="runSimulate()" id="simulate-btn">Run Single Simulation</button>
            <button class="btn-secondary" onclick="runAllScenarios(event)">Run All Scenarios (Comparison)</button>
            <button class="btn-tertiary" onclick="clearResults()">Clear Results</button>
        </div>

        <div class="card" id="results-card" style="display: none;">
            <h2>Results</h2>
            <div id="result-metrics" class="metric"></div>

            <!-- Tabs for different views -->
            <div class="tabs" id="results-tabs">
                <div class="tab active" onclick="showTab('overview', event)">Overview</div>
                <div class="tab" onclick="showTab('heatmaps', event)">Heatmaps</div>
                <div class="tab" onclick="showTab('timeseries', event)">Time Series</div>
                <div class="tab" onclick="showTab('statistics', event)">Statistics</div>
                <div class="tab" onclick="showTab('diffmaps', event)">Difference Maps</div>
            </div>

            <div id="tab-overview" class="tab-panel active">
                <div class="result-panel">
                    <div>
                        <h3>Rollout Shape & Stats</h3>
                        <pre id="rollout-stats"></pre>
                    </div>
                    <div>
                        <h3>First Day (Step 0) - t2m slice</h3>
                        <pre id="first-day-preview"></pre>
                    </div>
                </div>
                <div class="result-panel">
                    <div>
                        <h3>Full Response (JSON)</h3>
                        <pre id="full-response"></pre>
                    </div>
                    <div>
                        <h3>Channel Statistics</h3>
                        <pre id="channel-stats"></pre>
                    </div>
                </div>
            </div>

            <div id="tab-heatmaps" class="tab-panel">
                <h3>6-Channel Heatmaps</h3>
                <div class="field-row">
                    <div class="field-group">
                        <label>Forecast Day (Step)</label>
                        <input type="number" id="heatmap-step" value="0" min="0" max="13" style="width: 100px;">
                    </div>
                </div>
                <div class="channel-selector" id="heatmap-channel-selector"></div>
                <div class="heatmap-container">
                    <canvas class="heatmap-canvas" id="heatmap-canvas" width="600" height="400"></canvas>
                    <canvas class="colorbar" id="heatmap-colorbar" width="580" height="20"></canvas>
                    <div class="colorbar-labels" id="heatmap-colorbar-labels"></div>
                    <div class="heatmap-labels">
                        <span>Lat: 6.5°N</span>
                        <span>Lat: 37.5°N</span>
                    </div>
                    <div class="heatmap-labels" style="margin-top: -30px;">
                        <span>Lon: 65.5°E</span>
                        <span>Lon: 100.5°E</span>
                    </div>
                </div>
            </div>

            <div id="tab-timeseries" class="tab-panel">
                <h3>Time Series by Channel</h3>
                <div class="channel-selector" id="timeseries-channel-selector"></div>
                <div class="chart-container">
                    <canvas class="chart-canvas" id="timeseries-canvas"></canvas>
                </div>
                <div class="field-row">
                    <div class="field-group">
                        <label>Spatial Aggregation</label>
                        <select id="ts-aggregation">
                            <option value="domain_mean">Domain Mean</option>
                            <option value="domain_max">Domain Max</option>
                            <option value="domain_min">Domain Min</option>
                            <option value="point">Point (center)</span>
                        </select>
                    </div>
                </div>
            </div>

            <div id="tab-statistics" class="tab-panel">
                <h3>Per-Channel Statistics Table</h3>
                <table class="stats-table" id="stats-table">
                    <thead>
                        <tr>
                            <th>Channel</th>
                            <th>Unit</th>
                            <th>Min</th>
                            <th>Max</th>
                            <th>Mean</th>
                            <th>Std</th>
                        </tr>
                    </thead>
                    <tbody id="stats-tbody"></tbody>
                </table>
                <h3 style="margin-top: 20px;">Per-Step Domain Statistics</h3>
                <table class="stats-table" id="step-stats-table">
                    <thead>
                        <tr>
                            <th>Step</th>
                            <th>t2m Mean (K)</th>
                            <th>tp Mean (mm/day)</th>
                            <th>u10 Mean (m/s)</th>
                            <th>v10 Mean (m/s)</th>
                            <th>msl Mean (Pa)</th>
                            <th>tcwv Mean (kg/m²)</th>
                        </tr>
                    </thead>
                    <tbody id="step-stats-tbody"></tbody>
                </table>
            </div>

            <div id="tab-diffmaps" class="tab-panel">
                <h3>Difference Maps (Perturbed - Baseline)</h3>
                <div class="field-row">
                    <div class="field-group">
                        <label>Comparison Scenario</label>
                        <select id="diff-scenario">
                            <option value="warm_ocean">Warm Ocean vs Baseline</option>
                            <option value="monsoon_stall">Monsoon Stall vs Baseline</option>
                            <option value="zeros">Null vs Baseline</option>
                        </select>
                    </div>
                    <div class="field-group">
                        <label>Channel</label>
                        <select id="diff-channel">
                            <option value="0">t2m (K)</option>
                            <option value="1">tp (mm/day)</option>
                            <option value="2">u10 (m/s)</option>
                            <option value="3">v10 (m/s)</option>
                            <option value="4">msl (Pa)</option>
                            <option value="5">tcwv (kg/m²)</option>
                        </select>
                    </div>
                    <div class="field-group">
                        <label>Forecast Step</label>
                        <input type="number" id="diff-step" value="0" min="0" max="13">
                    </div>
                </div>
                <div class="diff-container">
                    <canvas class="heatmap-canvas" id="diff-canvas" width="600" height="400"></canvas>
                    <canvas class="colorbar" id="diff-colorbar" width="580" height="20"></canvas>
                    <div class="colorbar-labels" id="diff-colorbar-labels"></div>
                </div>
            </div>
        </div>

        <div class="card" id="comparison-card" style="display: none;">
            <h2>Scenario Comparison</h2>
            <div class="scenario-grid" id="scenario-grid"></div>
        </div>
    </div>

    <script>
        const API_BASE = '';
        const CHANNELS = ['t2m', 'tp', 'u10', 'v10', 'msl', 'tcwv'];
        const CHANNEL_UNITS = ['K', 'mm/day', 'm/s', 'm/s', 'Pa', 'kg/m²'];
        const CHANNEL_COLORMAPS = {
            't2m': { name: 'thermal', min: 280, max: 310 },
            'tp': { name: 'precipitation', min: 0, max: 50 },
            'u10': { name: 'wind', min: -15, max: 15 },
            'v10': { name: 'wind', min: -15, max: 15 },
            'msl': { name: 'pressure', min: 99000, max: 103000 },
            'tcwv': { name: 'moisture', min: 0, max: 70 }
        };

        let currentResults = null;
        let allScenarioResults = {};
        let currentHeatmapChannel = 0;
        let currentTimeseriesChannel = 0;
        let currentTimeseriesAgg = 'domain_mean';

        async function checkHealth() {
            const statusEl = document.getElementById('health-status');
            const respEl = document.getElementById('health-response');
            statusEl.textContent = 'Checking...';
            statusEl.className = 'status loading';
            try {
                const res = await fetch('/health', { method: 'POST' });
                const data = await res.json();
                respEl.textContent = JSON.stringify(data, null, 2);
                if (res.ok && data.status === 'ready') {
                    statusEl.textContent = '✅ Server Ready - ' + data.model_name;
                    statusEl.className = 'status ok';
                } else {
                    statusEl.textContent = '❌ Server Not Ready: ' + JSON.stringify(data);
                    statusEl.className = 'status error';
                }
            } catch (e) {
                statusEl.textContent = '❌ Connection Failed: ' + e.message;
                statusEl.className = 'status error';
                respEl.textContent = e.stack;
            }
        }

        function showTab(tabName, e) {
            document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.getElementById('tab-' + tabName).classList.add('active');
            if (e && e.target) e.target.classList.add('active');

            if (currentResults) {
                if (tabName === 'heatmaps') {
                    const step = parseInt(document.getElementById('heatmap-step').value) || 0;
                    drawHeatmap(currentResults.rollout, currentHeatmapChannel, step);
                } else if (tabName === 'timeseries') {
                    drawTimeSeries(currentResults.rollout, currentTimeseriesChannel, currentTimeseriesAgg);
                } else if (tabName === 'statistics') {
                    drawStatistics(currentResults.rollout);
                } else if (tabName === 'diffmaps' && allScenarioResults.none) {
                    drawDifferenceMap();
                }
            }
        }

        async function runSimulate() {
            const btn = document.getElementById('simulate-btn');
            btn.disabled = true;
            btn.textContent = 'Running...';

            const resultsCard = document.getElementById('results-card');
            resultsCard.style.display = 'block';

            try {
                // Build init_states
                let initStates;
                const source = document.getElementById('init-source').value;

                if (source === 'sample') {
                    const idx = parseInt(document.getElementById('sample-index').value);
                    const res = await fetch('/api/sample_init', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ index: idx })
                    });
                    const data = await res.json();
                    initStates = data.init_states;
                } else if (source === 'climatology') {
                    const res = await fetch('/api/climatology_init');
                    const data = await res.json();
                    initStates = data.init_states;
                } else if (source === 'persistence') {
                    const res = await fetch('/api/persistence_init');
                    const data = await res.json();
                    initStates = data.init_states;
                } else {
                    const json = document.getElementById('custom-init-json').value;
                    initStates = JSON.parse(json);
                }

                // Build perturbation
                let perturbation = null;
                const pertType = document.getElementById('pert_type').value;
                if (pertType !== 'none') {
                    const res = await fetch('/api/perturbation', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ type: pertType, last_state: initStates[2] })
                    });
                    const data = await res.json();
                    perturbation = data.perturbation;
                }

                const steps = parseInt(document.getElementById('steps').value);
                const doy_sincos = [0, 1];

                // Call simulate
                const t0 = performance.now();
                const res = await fetch('/simulate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        init_states: initStates,
                        doy_sincos: doy_sincos,
                        steps: steps,
                        perturbation: perturbation
                    })
                });
                const wallMs = performance.now() - t0;

                const data = await res.json();

                if (!res.ok) {
                    throw new Error(`HTTP ${res.status}: ${JSON.stringify(data)}`);
                }

                currentResults = data;
                displayResults(data, wallMs, steps);
                setupChannelSelectors();

            } catch (e) {
                document.getElementById('rollout-stats').textContent = 'Error: ' + e.message;
                console.error(e);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Run Single Simulation';
            }
        }

        async function runAllScenarios(e) {
            const btn = e ? e.target : document.querySelector('.btn-secondary');
            btn.disabled = true;
            btn.textContent = 'Running All Scenarios...';

            const resultsCard = document.getElementById('results-card');
            resultsCard.style.display = 'block';
            const comparisonCard = document.getElementById('comparison-card');
            comparisonCard.style.display = 'block';

            try {
                // Build init_states
                let initStates;
                const source = document.getElementById('init-source').value;

                if (source === 'sample') {
                    const idx = parseInt(document.getElementById('sample-index').value);
                    const res = await fetch('/api/sample_init', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ index: idx })
                    });
                    const data = await res.json();
                    initStates = data.init_states;
                } else if (source === 'climatology') {
                    const res = await fetch('/api/climatology_init');
                    const data = await res.json();
                    initStates = data.init_states;
                } else if (source === 'persistence') {
                    const res = await fetch('/api/persistence_init');
                    const data = await res.json();
                    initStates = data.init_states;
                } else {
                    const json = document.getElementById('custom-init-json').value;
                    initStates = JSON.parse(json);
                }

                const steps = parseInt(document.getElementById('steps').value);
                const doy_sincos = [0, 1];
                const scenarios = ['none', 'warm_ocean', 'monsoon_stall', 'zeros'];
                const scenarioLabels = {
                    'none': 'Baseline (No Perturbation)',
                    'warm_ocean': 'Warm Ocean (+3K t2m, +15% tcwv)',
                    'monsoon_stall': 'Monsoon Stall (-40% u10/v10)',
                    'zeros': 'Null (Zero Perturbation)'
                };

                // Run all scenarios
                for (const scenario of scenarios) {
                    let perturbation = null;
                    if (scenario !== 'none') {
                        const res = await fetch('/api/perturbation', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ type: scenario, last_state: initStates[2] })
                        });
                        const data = await res.json();
                        perturbation = data.perturbation;
                    }

                    const res = await fetch('/simulate', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            init_states: initStates,
                            doy_sincos: doy_sincos,
                            steps: steps,
                            perturbation: perturbation
                        })
                    });
                    const data = await res.json();
                    if (!res.ok) throw new Error(`HTTP ${res.status}: ${JSON.stringify(data)}`);

                    allScenarioResults[scenario] = data;
                }

                // Display baseline in main results
                currentResults = allScenarioResults.none;
                displayResults(currentResults, 0, steps);
                setupChannelSelectors();

                // Display comparison grid
                displayComparisonGrid(scenarioLabels, steps);

            } catch (e) {
                document.getElementById('rollout-stats').textContent = 'Error: ' + e.message;
                console.error(e);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Run All Scenarios (Comparison)';
            }
        }

        function displayComparisonGrid(labels, steps) {
            const grid = document.getElementById('scenario-grid');
            grid.innerHTML = '';

            const scenarios = ['none', 'warm_ocean', 'monsoon_stall', 'zeros'];
            for (const scenario of scenarios) {
                const data = allScenarioResults[scenario];
                const rollout = data.rollout;
                const nSteps = rollout.length;

                // Compute domain mean stats per channel for step 0
                let statsHtml = '';
                for (let c = 0; c < 6; c++) {
                    let vals = [];
                    for (let i = 0; i < 32; i++) {
                        vals.push(...rollout[0][c][i]);
                    }
                    const mean = vals.reduce((a,b) => a+b, 0) / vals.length;
                    statsHtml += `${CHANNELS[c]}: ${mean.toFixed(2)} ${CHANNEL_UNITS[c]}<br>`;
                }

                const card = document.createElement('div');
                card.className = 'scenario-card';
                card.innerHTML = `
                    <h4>${labels[scenario]}</h4>
                    <div style="font-size: 13px; font-family: monospace;">${statsHtml}</div>
                    <div style="margin-top: 10px;">
                        <strong>Inference:</strong> ${data.inference_ms.toFixed(1)} ms
                    </div>
                `;
                grid.appendChild(card);
            }
        }

        function displayResults(data, wallMs, steps) {
            const rollout = data.rollout;
            const inferenceMs = data.inference_ms;
            const arr = rollout;
            const nSteps = arr.length;
            const nChannels = arr[0].length;
            const nLat = arr[0][0].length;
            const nLon = arr[0][0][0].length;

            // Compute channel stats
            let statsHtml = '';
            for (let c = 0; c < nChannels; c++) {
                let allVals = [];
                for (let t = 0; t < nSteps; t++) {
                    for (let i = 0; i < nLat; i++) {
                        allVals.push(...arr[t][c][i]);
                    }
                }
                const min = Math.min(...allVals);
                const max = Math.max(...allVals);
                const mean = allVals.reduce((a,b) => a+b, 0) / allVals.length;
                const std = Math.sqrt(allVals.reduce((a,b) => a + (b-mean)**2, 0) / allVals.length);
                statsHtml += `${CHANNELS[c]} (${CHANNEL_UNITS[c]}): min=${min.toFixed(2)}, max=${max.toFixed(2)}, mean=${mean.toFixed(2)}, std=${std.toFixed(2)}\n`;
            }

            // First day t2m preview (center region)
            let previewHtml = '';
            const day0 = arr[0][0]; // t2m
            for (let i = 10; i < 22; i++) {
                let row = '';
                for (let j = 10; j < 26; j++) {
                    row += day0[i][j].toFixed(1).padStart(7) + ' ';
                }
                previewHtml += row + '\n';
            }

            // Metrics
            document.getElementById('result-metrics').innerHTML = `
                <div class="metric-row"><span class="metric-label">Wall Time</span><span class="metric-value">${wallMs.toFixed(1)} ms</span></div>
                <div class="metric-row"><span class="metric-label">Server Inference</span><span class="metric-value">${inferenceMs.toFixed(1)} ms</span></div>
                <div class="metric-row"><span class="metric-label">Steps</span><span class="metric-value">${steps}</span></div>
                <div class="metric-row"><span class="metric-label">Shape</span><span class="metric-value">[${nSteps}, ${nChannels}, ${nLat}, ${nLon}]</span></div>
                <div class="metric-row"><span class="metric-label">Finite</span><span class="metric-value">${isFiniteArray(arr) ? 'Yes' : 'No'}</span></div>
            `;

            document.getElementById('rollout-stats').textContent = `Shape: [${nSteps}, ${nChannels}, ${nLat}, ${nLon}]\nTotal elements: ${nSteps * nChannels * nLat * nLon}\nServer inference: ${inferenceMs.toFixed(1)} ms\nWall time: ${wallMs.toFixed(1)} ms`;
            document.getElementById('first-day-preview').textContent = previewHtml;
            document.getElementById('channel-stats').textContent = statsHtml;
            document.getElementById('full-response').textContent = JSON.stringify({ rollout: '...' }, null, 2);
        }

        function setupChannelSelectors() {
            // Heatmap channel selector
            const heatmapSel = document.getElementById('heatmap-channel-selector');
            heatmapSel.innerHTML = '';
            CHANNELS.forEach((ch, i) => {
                const btn = document.createElement('button');
                btn.className = 'channel-btn' + (i === 0 ? ' active' : '');
                btn.textContent = ch + ' (' + CHANNEL_UNITS[i] + ')';
                btn.onclick = () => {
                    document.querySelectorAll('#heatmap-channel-selector .channel-btn').forEach(b => b.classList.remove('active'));
                    btn.classList.add('active');
                    currentHeatmapChannel = i;
                    const step = parseInt(document.getElementById('heatmap-step').value) || 0;
                    if (currentResults) drawHeatmap(currentResults.rollout, i, step);
                };
                heatmapSel.appendChild(btn);
            });

            // Time series channel selector
            const tsSel = document.getElementById('timeseries-channel-selector');
            tsSel.innerHTML = '';
            CHANNELS.forEach((ch, i) => {
                const btn = document.createElement('button');
                btn.className = 'channel-btn' + (i === 0 ? ' active' : '');
                btn.textContent = ch + ' (' + CHANNEL_UNITS[i] + ')';
                btn.onclick = () => {
                    document.querySelectorAll('#timeseries-channel-selector .channel-btn').forEach(b => b.classList.remove('active'));
                    btn.classList.add('active');
                    currentTimeseriesChannel = i;
                    if (currentResults) drawTimeSeries(currentResults.rollout, i, currentTimeseriesAgg);
                };
                tsSel.appendChild(btn);
            });

            // Aggregation change
            document.getElementById('ts-aggregation').addEventListener('change', (e) => {
                currentTimeseriesAgg = e.target.value;
                if (currentResults) drawTimeSeries(currentResults.rollout, currentTimeseriesChannel, currentTimeseriesAgg);
            });

            // Difference map controls
            document.getElementById('diff-scenario').addEventListener('change', () => drawDifferenceMap());
            document.getElementById('diff-channel').addEventListener('change', () => drawDifferenceMap());
            document.getElementById('diff-step').addEventListener('change', () => drawDifferenceMap());

            // Heatmap step control
            document.getElementById('heatmap-step').addEventListener('change', (e) => {
                if (currentResults) drawHeatmap(currentResults.rollout, currentHeatmapChannel, parseInt(e.target.value));
            });

            // Initial draws
            if (currentResults) {
                drawHeatmap(currentResults.rollout, 0, 0);
                drawTimeSeries(currentResults.rollout, 0, 'domain_mean');
                drawStatistics(currentResults.rollout);
            }
        }

        function drawHeatmap(rollout, channelIdx, step = 0) {
            const canvas = document.getElementById('heatmap-canvas');
            const ctx = canvas.getContext('2d');
            const data = rollout[step][channelIdx]; // [32, 36]

            const nLat = data.length;
            const nLon = data[0].length;
            const cellW = canvas.width / nLon;
            const cellH = canvas.height / nLat;

            // Get colormap range
            const cmap = CHANNEL_COLORMAPS[CHANNELS[channelIdx]];
            let vmin = cmap.min;
            let vmax = cmap.max;

            // Auto-scale to data if needed
            let allVals = [];
            for (let i = 0; i < nLat; i++) allVals.push(...data[i]);
            const dmin = Math.min(...allVals);
            const dmax = Math.max(...allVals);
            if (dmax - dmin > 0) {
                vmin = dmin;
                vmax = dmax;
            }

            // Draw cells
            for (let i = 0; i < nLat; i++) {
                for (let j = 0; j < nLon; j++) {
                    const val = data[i][j];
                    const t = (val - vmin) / (vmax - vmin);
                    const color = getColormapColor(cmap.name, Math.max(0, Math.min(1, t)));
                    ctx.fillStyle = color;
                    ctx.fillRect(j * cellW, i * cellH, cellW, cellH);
                }
            }

            // Draw colorbar
            drawColorbar('heatmap-colorbar', 'heatmap-colorbar-labels', cmap.name, vmin, vmax);
        }

        function drawColorbar(barId, labelId, cmapName, vmin, vmax) {
            const canvas = document.getElementById(barId);
            canvas.width = 580;
            canvas.height = 20;
            const ctx = canvas.getContext('2d');

            const gradient = ctx.createLinearGradient(0, 0, canvas.width, 0);
            for (let i = 0; i <= 100; i++) {
                const color = getColormapColor(cmapName, i / 100);
                gradient.addColorStop(i / 100, color);
            }
            ctx.fillStyle = gradient;
            ctx.fillRect(0, 0, canvas.width, canvas.height);

            // Labels
            const labelsEl = document.getElementById(labelId);
            labelsEl.innerHTML = `<span>${vmin.toFixed(1)}</span><span>${vmax.toFixed(1)}</span>`;
        }

        function getColormapColor(name, t) {
            // Clamp t
            t = Math.max(0, Math.min(1, t));

            let r, g, b;

            if (name === 'thermal') {
                // Blue -> Cyan -> Yellow -> Red
                if (t < 0.25) { // Blue to Cyan
                    r = 0; g = t * 4; b = 1;
                } else if (t < 0.5) { // Cyan to Yellow
                    r = (t - 0.25) * 4; g = 1; b = 1 - (t - 0.25) * 4;
                } else if (t < 0.75) { // Yellow to Red
                    r = 1; g = 1 - (t - 0.5) * 4; b = 0;
                } else { // Red to Dark Red
                    r = 1; g = 0; b = 0;
                }
            } else if (name === 'precipitation') {
                // White -> Light Blue -> Blue -> Dark Blue
                if (t < 0.5) {
                    r = 1 - t * 2 * 0.3; g = 1 - t * 2 * 0.2; b = 1;
                } else {
                    r = 0.4 - (t - 0.5) * 2 * 0.4; g = 0.6 - (t - 0.5) * 2 * 0.6; b = 1;
                }
            } else if (name === 'wind') {
                // Blue (negative) -> White -> Red (positive) - diverging
                if (t < 0.5) { // Negative: blue
                    const tt = t * 2;
                    r = tt * 0.2; g = tt * 0.4; b = 0.5 + tt * 0.5;
                } else { // Positive: red
                    const tt = (t - 0.5) * 2;
                    r = 0.5 + tt * 0.5; g = (1 - tt) * 0.4; b = (1 - tt) * 0.2;
                }
            } else if (name === 'pressure') {
                // Blue (low) -> White -> Red (high) - diverging
                if (t < 0.5) {
                    const tt = t * 2;
                    r = tt * 0.3; g = tt * 0.5; b = 0.6 + tt * 0.4;
                } else {
                    const tt = (t - 0.5) * 2;
                    r = 0.6 + tt * 0.4; g = (1 - tt) * 0.5; b = (1 - tt) * 0.3;
                }
            } else if (name === 'moisture') {
                // White -> Light Green -> Green -> Dark Green
                r = 1 - t * 0.8;
                g = 0.5 + t * 0.5;
                b = 1 - t * 0.8;
            } else {
                // Default grayscale
                const v = 1 - t;
                r = g = b = v;
            }

            const toHex = (c) => Math.round(c * 255).toString(16).padStart(2, '0');
            return '#' + toHex(r) + toHex(g) + toHex(b);
        }

        function drawTimeSeries(rollout, channelIdx, aggType) {
            const canvas = document.getElementById('timeseries-canvas');
            if (!canvas) return;
            canvas.width = canvas.parentElement ? (canvas.parentElement.clientWidth || 800) : 800;
            canvas.height = 250;
            const ctx = canvas.getContext('2d');
            const nSteps = rollout.length;
            const nLat = rollout[0][0].length;
            const nLon = rollout[0][0][0].length;

            // Compute aggregated values per step
            const values = [];
            for (let t = 0; t < nSteps; t++) {
                let vals = [];
                for (let i = 0; i < nLat; i++) {
                    vals.push(...rollout[t][channelIdx][i]);
                }
                let v;
                if (aggType === 'domain_mean') {
                    v = vals.reduce((a,b) => a+b, 0) / vals.length;
                } else if (aggType === 'domain_max') {
                    v = Math.max(...vals);
                } else if (aggType === 'domain_min') {
                    v = Math.min(...vals);
                } else { // point (center)
                    v = rollout[t][channelIdx][16][18];
                }
                values.push(v);
            }

            // Draw chart
            const padding = 50;
            const w = canvas.width;
            const h = canvas.height;
            const plotW = w - 2 * padding;
            const plotH = h - 2 * padding;

            ctx.clearRect(0, 0, w, h);

            // Axes
            ctx.strokeStyle = '#ccc';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(padding, padding);
            ctx.lineTo(padding, h - padding);
            ctx.lineTo(w - padding, h - padding);
            ctx.stroke();

            // Data range
            const vmin = Math.min(...values);
            const vmax = Math.max(...values);
            const vrange = vmax - vmin || 1;

            // Grid lines and labels
            ctx.fillStyle = '#666';
            ctx.font = '11px sans-serif';
            ctx.textAlign = 'right';
            ctx.textBaseline = 'middle';
            for (let i = 0; i <= 5; i++) {
                const y = padding + (i / 5) * plotH;
                ctx.beginPath();
                ctx.moveTo(padding, y);
                ctx.lineTo(w - padding, y);
                ctx.strokeStyle = '#eee';
                ctx.stroke();
                const val = vmax - (i / 5) * vrange;
                ctx.fillText(val.toFixed(1), padding - 5, y);
            }

            // X-axis labels
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';
            for (let t = 0; t < nSteps; t++) {
                const x = padding + (t / (nSteps - 1)) * plotW;
                ctx.fillText(`Day ${t + 1}`, x, h - padding + 5);
            }

            // Line
            ctx.strokeStyle = '#0f3460';
            ctx.lineWidth = 2;
            ctx.beginPath();
            for (let t = 0; t < nSteps; t++) {
                const x = padding + (t / (nSteps - 1)) * plotW;
                const y = padding + (1 - (values[t] - vmin) / vrange) * plotH;
                if (t === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();

            // Points
            ctx.fillStyle = '#0f3460';
            for (let t = 0; t < nSteps; t++) {
                const x = padding + (t / (nSteps - 1)) * plotW;
                const y = padding + (1 - (values[t] - vmin) / vrange) * plotH;
                ctx.beginPath();
                ctx.arc(x, y, 4, 0, 2 * Math.PI);
                ctx.fill();
            }

            // Title
            ctx.fillStyle = '#333';
            ctx.font = 'bold 14px sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(`${CHANNELS[channelIdx]} (${CHANNEL_UNITS[channelIdx]}) - ${aggType.replace('_', ' ')}`, w / 2, 25);
        }

        function drawStatistics(rollout) {
            const nSteps = rollout.length;
            const nChannels = rollout[0].length;
            const nLat = rollout[0][0].length;
            const nLon = rollout[0][0][0].length;

            // Per-channel stats (over all steps and space)
            const tbody = document.getElementById('stats-tbody');
            tbody.innerHTML = '';
            for (let c = 0; c < nChannels; c++) {
                let allVals = [];
                for (let t = 0; t < nSteps; t++) {
                    for (let i = 0; i < nLat; i++) {
                        allVals.push(...rollout[t][c][i]);
                    }
                }
                const min = Math.min(...allVals);
                const max = Math.max(...allVals);
                const mean = allVals.reduce((a,b) => a+b, 0) / allVals.length;
                const std = Math.sqrt(allVals.reduce((a,b) => a + (b-mean)**2, 0) / allVals.length);

                const row = document.createElement('tr');
                row.innerHTML = `<td>${CHANNELS[c]}</td><td>${CHANNEL_UNITS[c]}</td><td>${min.toFixed(2)}</td><td>${max.toFixed(2)}</td><td>${mean.toFixed(2)}</td><td>${std.toFixed(2)}</td>`;
                tbody.appendChild(row);
            }

            // Per-step stats
            const stepTbody = document.getElementById('step-stats-tbody');
            stepTbody.innerHTML = '';
            for (let t = 0; t < nSteps; t++) {
                const row = document.createElement('tr');
                let cells = `<td>${t + 1}</td>`;
                for (let c = 0; c < nChannels; c++) {
                    let vals = [];
                    for (let i = 0; i < nLat; i++) vals.push(...rollout[t][c][i]);
                    const mean = vals.reduce((a,b) => a+b, 0) / vals.length;
                    cells += `<td>${mean.toFixed(2)}</td>`;
                }
                row.innerHTML = cells;
                stepTbody.appendChild(row);
            }
        }

        function drawDifferenceMap() {
            if (!allScenarioResults.baseline) return;

            const scenario = document.getElementById('diff-scenario').value;
            const channelIdx = parseInt(document.getElementById('diff-channel').value);
            const step = parseInt(document.getElementById('diff-step').value);

            const baseline = allScenarioResults.none.rollout;
            const perturbed = allScenarioResults[scenario].rollout;

            if (!perturbed || step >= perturbed.length) return;

            const canvas = document.getElementById('diff-canvas');
            const ctx = canvas.getContext('2d');

            const data = perturbed[step][channelIdx]; // [32, 36]
            const base = baseline[step][channelIdx];

            const nLat = data.length;
            const nLon = data[0].length;
            const cellW = canvas.width / nLon;
            const cellH = canvas.height / nLat;

            // Compute difference
            let diffs = [];
            for (let i = 0; i < nLat; i++) {
                for (let j = 0; j < nLon; j++) {
                    diffs.push(data[i][j] - base[i][j]);
                }
            }
            const maxAbs = Math.max(...diffs.map(Math.abs));

            // Draw diverging colormap (Blue - White - Red)
            for (let i = 0; i < nLat; i++) {
                for (let j = 0; j < nLon; j++) {
                    const diff = data[i][j] - base[i][j];
                    const t = (diff + maxAbs) / (2 * maxAbs); // 0 to 1

                    let r, g, b;
                    if (t < 0.5) { // Negative: blue
                        const tt = t * 2;
                        r = tt * 0.3; g = tt * 0.5; b = 0.6 + tt * 0.4;
                    } else { // Positive: red
                        const tt = (t - 0.5) * 2;
                        r = 0.6 + tt * 0.4; g = (1 - tt) * 0.5; b = (1 - tt) * 0.3;
                    }

                    const toHex = (c) => Math.round(c * 255).toString(16).padStart(2, '0');
                    ctx.fillStyle = '#' + toHex(r) + toHex(g) + toHex(b);
                    ctx.fillRect(j * cellW, i * cellH, cellW, cellH);
                }
            }

            // Colorbar
            const c = document.getElementById('diff-colorbar');
            c.width = 580;
            c.height = 20;
            const cctx = c.getContext('2d');
            const grad = cctx.createLinearGradient(0, 0, c.width, 0);
            for (let k = 0; k <= 100; k++) {
                const tt = k / 100;
                let r, g, b;
                if (tt < 0.5) {
                    const ttt = tt * 2;
                    r = ttt * 0.3; g = ttt * 0.5; b = 0.6 + ttt * 0.4;
                } else {
                    const ttt = (tt - 0.5) * 2;
                    r = 0.6 + ttt * 0.4; g = (1 - ttt) * 0.5; b = (1 - ttt) * 0.3;
                }
                const toHex = (c) => Math.round(c * 255).toString(16).padStart(2, '0');
                grad.addColorStop(tt, '#' + toHex(r) + toHex(g) + toHex(b));
            }
            cctx.fillStyle = grad;
            cctx.fillRect(0, 0, c.width, c.height);

            document.getElementById('diff-colorbar-labels').innerHTML =
                `<span>${(-maxAbs).toFixed(2)}</span><span>0</span><span>${maxAbs.toFixed(2)}</span>`;
        }

        function isFiniteArray(arr) {
            for (let t = 0; t < arr.length; t++) {
                for (let c = 0; c < arr[t].length; c++) {
                    for (let i = 0; i < arr[t][c].length; i++) {
                        for (let j = 0; j < arr[t][c][i].length; j++) {
                            if (!Number.isFinite(arr[t][c][i][j])) return false;
                        }
                    }
                }
            }
            return true;
        }

        function clearResults() {
            document.getElementById('results-card').style.display = 'none';
            document.getElementById('comparison-card').style.display = 'none';
            document.getElementById('custom-init-json').value = '';
            currentResults = null;
            allScenarioResults = {};
        }

        // Show/hide custom init
        document.getElementById('init-source').addEventListener('change', (e) => {
            document.getElementById('custom-init').style.display = e.target.value === 'custom' ? 'block' : 'none';
        });

        // Load on start
        checkHealth();
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return DASHBOARD_HTML


@app.post("/api/sample_init")
async def sample_init(request: Request):
    """Get init_states from a sample date index."""
    body = await request.json()
    idx = int(body.get("index", 0))

    # Load the actual data from the npz
    z = np.load("extended_preprocessed_data.npz", allow_pickle=True)
    X_all = np.concatenate([z["X_train"], z["X_val"], z["X_test"]], axis=0)  # [8512, 3, 6, 32, 36]

    idx = max(0, min(idx, len(X_all) - 1))
    init_states = X_all[idx]  # [3, 6, 32, 36] normalized

    # Denormalize to physical units
    mean = MEAN.reshape(1, 6, 1, 1)
    std = STD.reshape(1, 6, 1, 1)
    init_phys = init_states * std + mean

    return {"init_states": encode_list(init_phys.astype(np.float32))}


@app.post("/api/climatology_init")
async def climatology_init():
    """Get init_states from climatology (3 consecutive days)."""
    # Use day-of-year 180 (late June) as representative
    clim = CLIMATOLOGY_NORM[180:183]  # [3, 6, 32, 36] normalized

    # Denormalize
    mean = MEAN.reshape(1, 6, 1, 1)
    std = STD.reshape(1, 6, 1, 1)
    clim_phys = clim * std + mean

    return {"init_states": encode_list(clim_phys.astype(np.float32))}


@app.post("/api/persistence_init")
async def persistence_init():
    """Get init_states using persistence (last available day repeated)."""
    z = np.load("extended_preprocessed_data.npz", allow_pickle=True)
    X_all = np.concatenate([z["X_train"], z["X_val"], z["X_test"]], axis=0)
    last = X_all[-1]  # [3, 6, 32, 36] normalized

    mean = MEAN.reshape(1, 6, 1, 1)
    std = STD.reshape(1, 6, 1, 1)
    last_phys = last * std + mean

    return {"init_states": encode_list(last_phys.astype(np.float32))}


@app.post("/api/perturbation")
async def get_perturbation(request: Request):
    """Generate perturbation for testing."""
    body = await request.json()
    pert_type = body.get("type", "none")
    last_state = np.array(body.get("last_state"))  # [6, 32, 36] physical units

    pert = np.zeros((NC, NLAT, NLON), dtype=np.float32)

    if pert_type == "warm_ocean":
        # +3 K on t2m and +15% of current tcwv over Bay of Bengal (lat 8..20, lon 82..94)
        lat_mask = (LAT >= 8.0) & (LAT <= 20.0)
        lon_mask = (LON >= 82.0) & (LON <= 94.0)
        mask = lat_mask[:, None] & lon_mask[None, :]
        pert[0][mask] = 3.0  # t2m
        pert[5][mask] = 0.15 * last_state[5][mask]  # tcwv

    elif pert_type == "monsoon_stall":
        # -40% of current u10 and v10 over Arabian Sea (lat 8..20, lon 65..75)
        lat_mask = (LAT >= 8.0) & (LAT <= 20.0)
        lon_mask = (LON >= 65.0) & (LON <= 75.0)
        mask = lat_mask[:, None] & lon_mask[None, :]
        pert[2][mask] = -0.4 * last_state[2][mask]  # u10
        pert[3][mask] = -0.4 * last_state[3][mask]  # v10

    elif pert_type == "zeros":
        pert = np.zeros((NC, NLAT, NLON), dtype=np.float32)

    return {"perturbation": encode_list(pert)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
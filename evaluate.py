#!/usr/bin/env python3
"""
Evaluation script for MonsoonVerse trained model.
Evaluates best_model.pt on test set against persistence and climatology baselines.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import logging
import os
import json
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.FileHandler("evaluation.log"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

device = torch.device("cpu")
logger.info(f"Using device: {device}")

# Load preprocessed data
logger.info("Loading extended_preprocessed_data.npz...")
z = np.load("extended_preprocessed_data.npz", allow_pickle=True)

X_train = torch.from_numpy(z["X_train"]).float()
y_train = torch.from_numpy(z["y_train"]).float()
X_val = torch.from_numpy(z["X_val"]).float()
y_val = torch.from_numpy(z["y_val"]).float()
X_test = torch.from_numpy(z["X_test"]).float()
y_test = torch.from_numpy(z["y_test"]).float()
mean = torch.from_numpy(z["mean"]).float().view(1, 1, 6, 1, 1)
std = torch.from_numpy(z["std"]).float().view(1, 1, 6, 1, 1)
static = torch.from_numpy(z["static"]).float()
climatology_norm = torch.from_numpy(z["climatology_norm"]).float()

logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Import model from train.py
from train import MonsoonModel

def denormalize(tensor, mean, std):
    """Denormalize tensor with shape [steps, 6, 32, 36] or [B, 6, 32, 36] or [B, 1, 6, 32, 36]."""
    # mean/std shape: [1, 1, 6, 1, 1]
    # tensor shape: [steps, 6, 32, 36] -> need [steps, 1, 6, 1, 1] for broadcasting
    if tensor.ndim == 4:  # [steps, 6, 32, 36] or [B, 6, 32, 36]
        mean = mean.squeeze(0)  # [1, 6, 1, 1]
        std = std.squeeze(0)    # [1, 6, 1, 1]
    return tensor * std + mean

def compute_rmse(pred, true):
    """Latitude-weighted RMSE per channel."""
    lat = torch.linspace(6.5, 37.5, 32)
    weights = torch.cos(torch.deg2rad(lat)).view(1, 1, 32, 1)
    weights = weights / weights.mean()
    se = (pred - true) ** 2
    weighted_se = se * weights
    rmse = torch.sqrt(weighted_se.mean(dim=(-2, -1)))
    return rmse.mean(dim=0)

def compute_mae(pred, true):
    """Latitude-weighted MAE per channel."""
    lat = torch.linspace(6.5, 37.5, 32)
    weights = torch.cos(torch.deg2rad(lat)).view(1, 1, 32, 1)
    weights = weights / weights.mean()
    ae = torch.abs(pred - true)
    weighted_ae = ae * weights
    mae = weighted_ae.mean(dim=(-2, -1))
    return mae.mean(dim=0)

def rollout(model, init_states, steps, static_fields, device):
    """Autoregressive rollout."""
    model.eval()
    with torch.no_grad():
        state = init_states.unsqueeze(0).to(device)
        static_b = static_fields.to(device)
        outputs = []
        for _ in range(steps):
            pred = model(state, static_b)
            outputs.append(pred.squeeze(0).cpu())
            state = torch.cat([state[:, 1:], pred.unsqueeze(1)], dim=1)
        return torch.stack(outputs)

def get_climatology_for_date(target_date_idx, z):
    """Get climatology for a specific date index."""
    if target_date_idx < len(z["sample_dates"]):
        target_date = z["sample_dates"][target_date_idx]
        target_date64 = np.datetime64(target_date, 'D')
        year = int(str(target_date)[:4])
        year_start = np.datetime64(f"{year}-01-01", 'D')
        doy = int((target_date64 - year_start) / np.timedelta64(1, 'D'))
        return climatology_norm[doy % 366]
    return climatology_norm[0]

def main():
    os.makedirs("results", exist_ok=True)

    # Load best model
    model = MonsoonModel().to(device)
    ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("Loaded best_model.pt")

    batch_size = 8
    criterion = nn.MSELoss()

    # Test loader
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Test loss (1-step)
    test_loss = 0
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).squeeze(1)
            pred = model(X_batch, static.to(device))
            loss = criterion(pred, y_batch)
            test_loss += loss.item() * X_batch.size(0)
    test_loss = test_loss / len(test_loader.dataset)
    logger.info(f"Test loss (1-step MSE): {test_loss:.6f}")

    # Full evaluation: multi-step rollout
    logger.info("Running multi-step rollout evaluation on test set...")
    steps = 10

    all_model_rmse = []
    all_model_mae = []
    all_persist_rmse = []
    all_persist_mae = []
    all_clim_rmse = []
    all_clim_mae = []

    with torch.no_grad():
        for i in range(len(test_dataset)):
            X_sample, y_sample = test_dataset[i]
            X_sample = X_sample.to(device)  # [3, 6, 32, 36]
            y_sample = y_sample.to(device).squeeze(0)  # [6, 32, 36]

            # Target date for climatology
            target_date_idx = i + len(X_train) + len(X_val) + 3
            clim = get_climatology_for_date(target_date_idx, z).to(device)  # [6, 32, 36]

            # Model rollout
            pred_rollout = rollout(model, X_sample, steps, static, device)  # [10, 6, 32, 36]

            # True rollout - we need actual future days
            # For proper evaluation, use y_test sequence
            # y_test[i] is the first target day, but we need 10 days
            # We'll compare step by step where we have ground truth
            # For days beyond y_test, we use the next samples

            # Build true rollout from test set
            true_rollout = []
            for s in range(steps):
                idx = i + s
                if idx < len(test_dataset):
                    _, y_true = test_dataset[idx]
                    true_rollout.append(y_true.squeeze(0))
                else:
                    # Use climatology for days beyond test set
                    next_date_idx = target_date_idx + s
                    true_rollout.append(get_climatology_for_date(next_date_idx, z))
            true_rollout = torch.stack(true_rollout)  # [steps, 6, 32, 36]

            # Persistence baseline (last input day repeated)
            persist = X_sample[-1:].repeat(steps, 1, 1, 1)  # [steps, 6, 32, 36]

            # Climatology baseline
            clim_rollout = clim.unsqueeze(0).repeat(steps, 1, 1, 1)  # [steps, 6, 32, 36]

            # Denormalize for physical unit metrics
            pred_dn = denormalize(pred_rollout, mean.to(device), std.to(device))
            true_dn = denormalize(true_rollout, mean.to(device), std.to(device))
            persist_dn = denormalize(persist, mean.to(device), std.to(device))
            clim_dn = denormalize(clim_rollout, mean.to(device), std.to(device))

            # Compute metrics
            model_rmse = compute_rmse(pred_dn, true_dn).cpu().numpy()
            model_mae = compute_mae(pred_dn, true_dn).cpu().numpy()
            persist_rmse = compute_rmse(persist_dn, true_dn).cpu().numpy()
            persist_mae = compute_mae(persist_dn, true_dn).cpu().numpy()
            clim_rmse = compute_rmse(clim_dn, true_dn).cpu().numpy()
            clim_mae = compute_mae(clim_dn, true_dn).cpu().numpy()

            all_model_rmse.append(model_rmse)
            all_model_mae.append(model_mae)
            all_persist_rmse.append(persist_rmse)
            all_persist_mae.append(persist_mae)
            all_clim_rmse.append(clim_rmse)
            all_clim_mae.append(clim_mae)

            if (i + 1) % 100 == 0:
                logger.info(f"  Evaluated {i+1}/{len(test_dataset)} samples")

    # Aggregate
    mean_model_rmse = np.mean(all_model_rmse, axis=0)
    mean_model_mae = np.mean(all_model_mae, axis=0)
    mean_persist_rmse = np.mean(all_persist_rmse, axis=0)
    mean_persist_mae = np.mean(all_persist_mae, axis=0)
    mean_clim_rmse = np.mean(all_clim_rmse, axis=0)
    mean_clim_mae = np.mean(all_clim_mae, axis=0)

    channels = ["t2m", "tp", "u10", "v10", "msl", "tcwv"]

    # Rainfall-specific metrics (channel 1 = tp)
    tp_idx = 1
    model_tp_rmse = float(mean_model_rmse[tp_idx])
    model_tp_mae = float(mean_model_mae[tp_idx])
    persist_tp_rmse = float(mean_persist_rmse[tp_idx])
    persist_tp_mae = float(mean_persist_mae[tp_idx])
    clim_tp_rmse = float(mean_clim_rmse[tp_idx])
    clim_tp_mae = float(mean_clim_mae[tp_idx])

    # Skill scores
    skill_vs_persist = 1 - mean_model_rmse / np.maximum(mean_persist_rmse, 1e-8)
    skill_vs_clim = 1 - mean_model_rmse / np.maximum(mean_clim_rmse, 1e-8)

    # Overall skill (vs best of persist/clim)
    overall_skill = float(1 - mean_model_rmse.mean() / min(mean_persist_rmse.mean(), mean_clim_rmse.mean()))

    # Convert to float lists for logging
    mean_model_rmse = mean_model_rmse.tolist()
    mean_model_mae = mean_model_mae.tolist()
    mean_persist_rmse = mean_persist_rmse.tolist()
    mean_persist_mae = mean_persist_mae.tolist()
    mean_clim_rmse = mean_clim_rmse.tolist()
    mean_clim_mae = mean_clim_mae.tolist()
    skill_vs_persist = skill_vs_persist.tolist()
    skill_vs_clim = skill_vs_clim.tolist()

    logger.info("\n=== EVALUATION RESULTS ===")
    logger.info(f"{'Channel':>8} | {'Model RMSE':>12} | {'Persist RMSE':>12} | {'Clim RMSE':>12} | {'Skill vs Persist':>15} | {'Skill vs Clim':>13}")
    logger.info("-" * 90)
    for i, ch in enumerate(channels):
        logger.info(f"{ch:>8} | {mean_model_rmse[i]:12.4f} | {mean_persist_rmse[i]:12.4f} | {mean_clim_rmse[i]:12.4f} | {skill_vs_persist[i]:15.4f} | {skill_vs_clim[i]:13.4f}")

    logger.info(f"\n{'Channel':>8} | {'Model MAE':>12} | {'Persist MAE':>12} | {'Clim MAE':>12}")
    logger.info("-" * 50)
    for i, ch in enumerate(channels):
        logger.info(f"{ch:>8} | {mean_model_mae[i]:12.4f} | {mean_persist_mae[i]:12.4f} | {mean_clim_mae[i]:12.4f}")

    logger.info(f"\n=== RAINFALL (tp) SPECIFIC ===")
    logger.info(f"Model TP RMSE: {model_tp_rmse:.4f}, MAE: {model_tp_mae:.4f}")
    logger.info(f"Persist TP RMSE: {persist_tp_rmse:.4f}, MAE: {persist_tp_mae:.4f}")
    logger.info(f"Clim TP RMSE: {clim_tp_rmse:.4f}, MAE: {clim_tp_mae:.4f}")
    logger.info(f"TP Skill vs Persist: {skill_vs_persist[tp_idx]:.4f}")
    logger.info(f"TP Skill vs Clim: {skill_vs_clim[tp_idx]:.4f}")

    logger.info(f"\nOverall skill (vs best ref): {overall_skill:.4f}")

    # Per-step skill (forecast horizon degradation)
    logger.info("\n=== PER-STEP SKILL (vs persistence) ===")
    # We need to compute per-step, so re-run with per-step accumulation
    per_step_model_rmse = np.zeros((steps, 6))
    per_step_persist_rmse = np.zeros((steps, 6))

    with torch.no_grad():
        for i in range(len(test_dataset)):
            X_sample, y_sample = test_dataset[i]
            X_sample = X_sample.to(device)
            y_sample = y_sample.to(device).squeeze(0)

            target_date_idx = i + len(X_train) + len(X_val) + 3
            clim = get_climatology_for_date(target_date_idx, z).to(device)

            pred_rollout = rollout(model, X_sample, steps, static, device)

            true_rollout = []
            for s in range(steps):
                idx = i + s
                if idx < len(test_dataset):
                    _, y_true = test_dataset[idx]
                    true_rollout.append(y_true.squeeze(0))
                else:
                    next_date_idx = target_date_idx + s
                    true_rollout.append(get_climatology_for_date(next_date_idx, z))
            true_rollout = torch.stack(true_rollout)

            persist = X_sample[-1:].repeat(steps, 1, 1, 1)

            pred_dn = denormalize(pred_rollout, mean.to(device), std.to(device))
            true_dn = denormalize(true_rollout, mean.to(device), std.to(device))
            persist_dn = denormalize(persist, mean.to(device), std.to(device))

            for s in range(steps):
                per_step_model_rmse[s] += compute_rmse(pred_dn[s:s+1], true_dn[s:s+1]).cpu().numpy()
                per_step_persist_rmse[s] += compute_rmse(persist_dn[s:s+1], true_dn[s:s+1]).cpu().numpy()

    per_step_model_rmse /= len(test_dataset)
    per_step_persist_rmse /= len(test_dataset)
    per_step_skill = 1 - per_step_model_rmse / np.maximum(per_step_persist_rmse, 1e-8)

    logger.info(f"{'Step':>4} | {'t2m':>8} | {'tp':>8} | {'u10':>8} | {'v10':>8} | {'msl':>8} | {'tcwv':>8}")
    logger.info("-" * 65)
    for s in range(steps):
        logger.info(f"{s+1:>4} | {per_step_skill[s,0]:8.4f} | {per_step_skill[s,1]:8.4f} | {per_step_skill[s,2]:8.4f} | {per_step_skill[s,3]:8.4f} | {per_step_skill[s,4]:8.4f} | {per_step_skill[s,5]:8.4f}")

    # Save results
    results = {
        "test_loss_mse": test_loss,
        "per_channel": {
            "model_rmse": mean_model_rmse,
            "model_mae": mean_model_mae,
            "persist_rmse": mean_persist_rmse,
            "persist_mae": mean_persist_mae,
            "clim_rmse": mean_clim_rmse,
            "clim_mae": mean_clim_mae,
            "skill_vs_persist": skill_vs_persist,
            "skill_vs_clim": skill_vs_clim,
        },
        "rainfall": {
            "model_rmse": float(model_tp_rmse),
            "model_mae": float(model_tp_mae),
            "persist_rmse": float(persist_tp_rmse),
            "persist_mae": float(persist_tp_mae),
            "clim_rmse": float(clim_tp_rmse),
            "clim_mae": float(clim_tp_mae),
            "skill_vs_persist": float(skill_vs_persist[tp_idx]),
            "skill_vs_clim": float(skill_vs_clim[tp_idx]),
        },
        "overall_skill": float(overall_skill),
        "per_step_skill": per_step_skill.tolist(),
        "channels": channels,
        "n_test_samples": len(test_dataset),
        "forecast_steps": steps,
    }

    with open("results/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved evaluation results to results/evaluation_results.json")
    logger.info("✅ Evaluation complete!")

if __name__ == "__main__":
    main()
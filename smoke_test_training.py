#!/usr/bin/env python3
"""
Small training smoke test for MonsoonVerse extended model.

Tests:
1. Model loads correctly
2. Forward pass works
3. Training step works
4. Validation works
5. 10-day rollout works
"""
from __future__ import annotations
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Device
device = torch.device("cpu")
logger.info(f"Using device: {device}")

# Constants
T_IN = 3  # History length (3 days)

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

climatology_norm = torch.from_numpy(z["climatology_norm"]).float()
static = torch.from_numpy(z["static"]).float()

logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# Simple U-Net style model for MonsoonVerse (handles 32x36 grid)
class MonsoonModel(nn.Module):
    def __init__(self, in_channels=18, out_channels=6, base_channels=64):
        super().__init__()
        self.in_channels = in_channels  # 3 days * 6 channels = 18
        self.out_channels = out_channels

        # Encoder - using stride=2 conv instead of pooling to handle odd dimensions
        self.enc1 = self._block(in_channels + 2, base_channels)  # +2 for static
        self.enc2 = self._block(base_channels, base_channels * 2, stride=2)  # 16x18
        self.enc3 = self._block(base_channels * 2, base_channels * 4, stride=2)  # 8x9
        self.enc4 = self._block(base_channels * 4, base_channels * 8, stride=2)  # 4x5

        # Decoder
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec4 = self._block(base_channels * 8 + base_channels * 4, base_channels * 4)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = self._block(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = self._block(base_channels * 2 + base_channels, base_channels)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = self._block(base_channels + in_channels + 2, out_channels, final=True)

    def _block(self, in_ch, out_ch, stride=1, final=False):
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        ]
        if not final:
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x, static_fields):
        # x: [B, 3, 6, 32, 36] -> [B, 18, 32, 36]
        B, T, C, H, W = x.shape
        x = x.view(B, T * C, H, W)

        # Add static fields (broadcast)
        static = static_fields.unsqueeze(0).repeat(B, 1, 1, 1)  # [B, 2, 32, 36]
        x = torch.cat([x, static], dim=1)  # [B, 20, 32, 36]

        # Encoder
        e1 = self.enc1(x)       # [B, 64, 32, 36]
        e2 = self.enc2(e1)      # [B, 128, 16, 18]
        e3 = self.enc3(e2)      # [B, 256, 8, 9]
        e4 = self.enc4(e3)      # [B, 512, 4, 5]

        # Decoder with explicit size matching
        d4 = self.up4(e4)       # [B, 512, 8, 10]
        # Crop to match e3 (8, 9)
        d4 = d4[:, :, :e3.shape[2], :e3.shape[3]]
        d4 = self.dec4(torch.cat([d4, e3], dim=1))  # [B, 256, 8, 9]

        d3 = self.up3(d4)       # [B, 256, 16, 18]
        d3 = self.dec3(torch.cat([d3, e2], dim=1))  # [B, 128, 16, 18]

        d2 = self.up2(d3)       # [B, 128, 32, 36]
        d2 = self.dec2(torch.cat([d2, e1], dim=1))  # [B, 64, 32, 36]

        d1 = self.up1(d2)       # [B, 64, 64, 72]
        # Crop to match x (32, 36)
        d1 = d1[:, :, :x.shape[2], :x.shape[3]]
        d1 = self.dec1(torch.cat([d1, x], dim=1))   # [B, 6, 32, 36]

        return d1  # [B, 6, 32, 36]


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device).squeeze(1)  # [B, 1, 6, 32, 36] -> [B, 6, 32, 36]

        optimizer.zero_grad()
        pred = model(X_batch, static.to(device))
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).squeeze(1)
            pred = model(X_batch, static.to(device))
            loss = criterion(pred, y_batch)
            total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


def rollout(model, init_states, steps, static_fields, device):
    """
    Autoregressive rollout.
    init_states: [3, 6, 32, 36] (normalized)
    Returns: [steps, 6, 32, 36] (normalized)
    """
    model.eval()
    with torch.no_grad():
        # Add batch dim
        state = init_states.unsqueeze(0).to(device)  # [1, 3, 6, 32, 36]
        # static_fields is [2, 32, 36], model expects no batch dim
        static_b = static_fields.to(device)

        outputs = []
        for _ in range(steps):
            pred = model(state, static_b)  # [1, 6, 32, 36]
            outputs.append(pred.squeeze(0).cpu())
            # Roll: drop oldest, add newest
            state = torch.cat([state[:, 1:], pred.unsqueeze(1)], dim=1)

        return torch.stack(outputs)  # [steps, 6, 32, 36]


def denormalize(tensor, mean, std):
    return tensor * std + mean


def compute_rmse(pred, true):
    """Latitude-weighted RMSE per channel."""
    # pred, true: [steps, 6, 32, 36] or [B, 6, 32, 36]
    # Latitude points: 6.5 to 37.5 inclusive = 32 points
    lat = torch.linspace(6.5, 37.5, 32)
    weights = torch.cos(torch.deg2rad(lat)).view(1, 1, 32, 1)
    weights = weights / weights.mean()

    se = (pred - true) ** 2
    weighted_se = se * weights
    rmse = torch.sqrt(weighted_se.mean(dim=(-2, -1)))  # [steps, 6] or [B, 6]
    return rmse.mean(dim=0)  # [6] - average over steps/batch


def main():
    # Hyperparameters
    batch_size = 8
    lr = 1e-3
    epochs = 1  # Smoke test: 1 epoch for quick validation
    steps = 10  # 10-day rollout for evaluation

    # Data loaders
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

    # Model
    model = MonsoonModel().to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Training loop
    logger.info("Starting smoke test training...")
    for epoch in range(epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        dt = time.time() - t0
        logger.info(f"Epoch {epoch+1}/{epochs}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}, time={dt:.1f}s")

    # Test loss
    test_loss = validate(model, test_loader, criterion, device)
    logger.info(f"Test loss: {test_loss:.6f}")

    # Rollout evaluation on a few test samples
    logger.info(f"Running {steps}-day rollout evaluation...")
    model.eval()

    # Persistence baseline (last input day repeated)
    # Climatology baseline

    all_rmse = []
    all_persist_rmse = []
    all_clim_rmse = []

    with torch.no_grad():
        for i in range(min(20, len(test_dataset))):  # Test on 20 samples
            X_sample, y_sample = test_dataset[i]
            X_sample = X_sample.to(device)  # [3, 6, 32, 36]
            y_sample = y_sample.to(device).squeeze(0)  # [1, 6, 32, 36] -> [6, 32, 36]

            # Get target date for climatology
            target_date_idx = i + len(train_dataset) + len(val_dataset) + 3  # T_IN = 3
            if target_date_idx < len(z["sample_dates"]):
                target_date = z["sample_dates"][target_date_idx]
                # Convert to datetime64[D] and extract day of year
                target_date64 = np.datetime64(target_date, 'D')
                year = int(str(target_date)[:4])
                year_start = np.datetime64(f"{year}-01-01", 'D')
                doy = int((target_date64 - year_start) / np.timedelta64(1, 'D'))
                clim = climatology_norm[doy % 366].to(device)  # [6, 32, 36]
            else:
                clim = climatology_norm[0].to(device)

            # Rollout
            pred_rollout = rollout(model, X_sample, steps, static, device)  # [10, 6, 32, 36]

            # True rollout (need future days - for now just use first day repeated)
            # For proper evaluation, we'd need the actual future sequence
            # For smoke test, compare first step only
            true_first = y_sample.unsqueeze(0)  # [1, 6, 32, 36]
            pred_first = pred_rollout[0:1]  # [1, 6, 32, 36]

            # Persistence (last input day)
            persist = X_sample[-1:].unsqueeze(0)  # [1, 6, 32, 36]

            # Denormalize for RMSE
            pred_dn = denormalize(pred_first, mean.to(device), std.to(device))
            true_dn = denormalize(true_first, mean.to(device), std.to(device))
            persist_dn = denormalize(persist, mean.to(device), std.to(device))
            clim_dn = denormalize(clim.unsqueeze(0), mean.to(device), std.to(device))

            rmse = compute_rmse(pred_dn, true_dn).cpu().numpy()
            persist_rmse = compute_rmse(persist_dn, true_dn).cpu().numpy()
            clim_rmse = compute_rmse(clim_dn, true_dn).cpu().numpy()

            all_rmse.append(rmse)
            all_persist_rmse.append(persist_rmse)
            all_clim_rmse.append(clim_rmse)

    mean_rmse = np.mean(all_rmse, axis=0)
    mean_persist = np.mean(all_persist_rmse, axis=0)
    mean_clim = np.mean(all_clim_rmse, axis=0)

    channels = ["t2m", "tp", "u10", "v10", "msl", "tcwv"]
    logger.info("\n=== SMOKE TEST RESULTS ===")
    logger.info(f"{'Channel':>8} | {'Model RMSE':>12} | {'Persist RMSE':>12} | {'Clim RMSE':>12} | {'Skill vs Persist':>15} | {'Skill vs Clim':>13}")
    logger.info("-" * 90)
    for i, ch in enumerate(channels):
        skill_p = 1 - mean_rmse[i] / mean_persist[i] if mean_persist[i] > 0 else 0
        skill_c = 1 - mean_rmse[i] / mean_clim[i] if mean_clim[i] > 0 else 0
        logger.info(f"{ch:>8} | {mean_rmse[i]:12.4f} | {mean_persist[i]:12.4f} | {mean_clim[i]:12.4f} | {skill_p:15.4f} | {skill_c:13.4f}")

    overall_skill = 1 - mean_rmse.mean() / min(mean_persist.mean(), mean_clim.mean())
    logger.info(f"\nOverall skill (vs best ref): {overall_skill:.4f}")

    # Save checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'mean': mean.squeeze().cpu().numpy(),
        'std': std.squeeze().cpu().numpy(),
        'epoch': epochs,
        'train_loss': train_loss,
        'val_loss': val_loss,
        'test_loss': test_loss,
        'overall_skill': overall_skill,
    }
    torch.save(checkpoint, "checkpoints/monsoonverse_wb2_2000_2023_smoke.pt")
    logger.info("Saved smoke test checkpoint to checkpoints/monsoonverse_wb2_2000_2023_smoke.pt")

    logger.info("✅ Smoke test complete!")
    return overall_skill > -0.5  # Very lenient for smoke test


if __name__ == "__main__":
    import os
    os.makedirs("checkpoints", exist_ok=True)
    success = main()
    exit(0 if success else 1)
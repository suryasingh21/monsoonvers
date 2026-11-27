#!/usr/bin/env python3
"""
Training script for MonsoonVerse extended model.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import logging
import time
import os
import shutil

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.FileHandler("training.log"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Device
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

from smoke_test_training import MonsoonModel, train_one_epoch, validate, denormalize, compute_rmse, rollout

def main():
    batch_size = 8
    lr = 1e-3
    epochs = 20
    patience = 5

    os.makedirs("checkpoints", exist_ok=True)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = MonsoonModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    epochs_no_improve = 0

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        logger.info(f"Epoch {epoch+1}/{epochs}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        # Save checkpoint
        ckpt_path = f"checkpoints/monsoonverse_epoch_{epoch+1}.pt"
        torch.save({'model_state_dict': model.state_dict()}, ckpt_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            shutil.copy(ckpt_path, "checkpoints/best_model.pt")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping triggered")
                break

    logger.info("Training complete.")

if __name__ == "__main__":
    main()

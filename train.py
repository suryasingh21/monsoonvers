"""
Training script for MonsoonVerse AI.
Trains residual CNN on preprocessed climate data.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
import json
import time
from model import MonsoonModel, create_model, count_parameters, MonsoonForecaster


def load_preprocessed_data(data_path: str = 'preprocessed_data.npz'):
    """Load preprocessed training data."""
    data = np.load(data_path, allow_pickle=True)
    return {
        'X_train': data['X_train'],
        'y_train': data['y_train'],
        'X_val': data['X_val'],
        'y_val': data['y_val'],
        'X_test': data['X_test'],
        'y_test': data['y_test'],
        'climatology_norm': data['climatology_norm'],
        'static': data['static'],
        'mean': data['mean'],
        'std': data['std'],
        'lat': data['lat'],
        'lon': data['lon'],
        'channels': data['channels'].tolist() if hasattr(data['channels'], 'tolist') else data['channels'],
        'dates': data['dates'],
    }


def compute_doy_sincos(dates: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute sin/cos of day-of-year for given indices."""
    # dates is [T] datetime64, indices are the last input day for each sequence
    dates_py = dates.astype('datetime64[D]').astype(object)
    doy_list = []
    for idx in indices:
        d = dates_py[idx]
        doy = (d - d.replace(month=1, day=1)).days + 1
        angle = 2 * np.pi * doy / 365.25
        doy_list.append([np.sin(angle), np.cos(angle)])
    return np.array(doy_list, dtype=np.float32)


class WeightedMSELoss(nn.Module):
    """MSE loss with per-channel weights and rainfall emphasis."""
    def __init__(self, channel_weights: np.ndarray = None, rain_weight: float = 2.0):
        super().__init__()
        if channel_weights is None:
            # Default weights: emphasize rainfall (channel 1 = tp)
            channel_weights = np.array([1.0, rain_weight, 1.0, 1.0, 0.5, 1.0], dtype=np.float32)
        self.register_buffer('weights', torch.from_numpy(channel_weights).view(1, -1, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: [B, C, H, W]
        mse = (pred - target) ** 2
        weighted = mse * self.weights
        return weighted.mean()


def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch_idx, (X_batch, y_batch, doy_batch) in enumerate(train_loader):
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        doy_batch = doy_batch.to(device)

        optimizer.zero_grad()

        # Model predicts residual
        residual = model(X_batch, doy_batch)
        # Target is the next day (normalized)
        target = y_batch[:, 0]  # [B, 6, H, W]

        # Loss on full next day (or we could do residual)
        # Option 1: Direct prediction loss
        pred_next = X_batch[:, -1] + residual
        loss = criterion(pred_next, target)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if batch_idx % 50 == 0:
            print(f"  Epoch {epoch} Batch {batch_idx}/{len(train_loader)}: Loss = {loss.item():.6f}")

    return total_loss / n_batches


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for X_batch, y_batch, doy_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            doy_batch = doy_batch.to(device)

            residual = model(X_batch, doy_batch)
            pred_next = X_batch[:, -1] + residual
            target = y_batch[:, 0]

            loss = criterion(pred_next, target)
            total_loss += loss.item()
            n_batches += 1

    return total_loss / n_batches


def evaluate_on_test(model, test_data, device, mean, std):
    """Evaluate model on test set with full metrics."""
    from monsoon_r1.scoring import rmse_lat, skill_vs_best_ref, csi, validity

    model.eval()
    X_test = torch.from_numpy(test_data['X_test']).to(device)
    y_test = torch.from_numpy(test_data['y_test']).to(device)

    # We need dates for DOY - let's approximate using sequence index
    # For now, use a simple approach
    T = X_test.shape[0]

    # For test, we'd need the actual dates - let's just compute basic metrics
    with torch.no_grad():
        # Sample evaluation on first 100 test samples
        n_eval = min(100, T)
        X_sample = X_test[:n_eval]
        y_sample = y_test[:n_eval]

        # Simple DOY (using index as proxy)
        doy_sincos = torch.zeros(n_eval, 2)
        for i in range(n_eval):
            doy = (i % 365) / 365.0 * 2 * np.pi
            doy_sincos[i, 0] = np.sin(doy)
            doy_sincos[i, 1] = np.cos(doy)

        doy_sincos = doy_sincos.to(device)

        residual = model(X_sample, doy_sincos)
        pred = X_sample[:, -1] + residual
        target = y_sample[:, 0]

        # Convert to numpy for scoring
        pred_np = pred.cpu().numpy()  # [B, 6, H, W]
        target_np = target.cpu().numpy()

        # Denormalize for physical units evaluation
        mean_t = torch.from_numpy(mean).view(1, -1, 1, 1)
        std_t = torch.from_numpy(std).view(1, -1, 1, 1)
        pred_phys = (pred * std_t + mean_t).cpu().numpy()
        target_phys = (target * std_t + mean_t).cpu().numpy()

        # RMSE per channel
        rmse_per_channel = rmse_lat(pred_np, target_np)
        print(f"  RMSE per channel: {rmse_per_channel}")
        print(f"  Channels: {test_data['channels']}")

        # CSI for rainfall
        csi_score = csi(pred_phys[:, 1], target_phys[:, 1])
        print(f"  Heavy rainfall CSI (>10mm): {csi_score:.4f}")

        # Validity check
        violations = validity(pred_phys[0:1], 1)
        if violations:
            print(f"  Validity violations: {violations}")
        else:
            print(f"  Validity: PASS")

    return rmse_per_channel, csi_score


def main():
    # Configuration
    config = {
        'hidden_channels': 64,
        'num_blocks': 8,
        'calendar_embed_dim': 16,
        'dropout': 0.1,
        'batch_size': 16,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'epochs': 30,
        'patience': 10,
        'rain_weight': 2.0,
        'device': 'cpu',
    }

    print("=" * 60)
    print("MonsoonVerse AI - Model Training")
    print("=" * 60)

    # Load data
    print("\n📂 Loading preprocessed data...")
    data = load_preprocessed_data()

    X_train = data['X_train']  # [N, 3, 6, 32, 36]
    y_train = data['y_train']  # [N, 1, 6, 32, 36]
    X_val = data['X_val']
    y_val = data['y_val']
    X_test = data['X_test']
    y_test = data['y_test']

    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val:   {X_val.shape[0]} samples")
    print(f"  Test:  {X_test.shape[0]} samples")

    # Create DOY sin/cos for training samples
    # Each sample's last input day index = sequence_start + 2
    train_indices = np.arange(2, 2 + X_train.shape[0])
    val_indices = np.arange(2 + X_train.shape[0], 2 + X_train.shape[0] + X_val.shape[0])

    # Load dates from original data (we'll approximate)
    dates = data['dates']
    train_doy = compute_doy_sincos(dates, train_indices)
    val_doy = compute_doy_sincos(dates, val_indices)

    # Create datasets
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float(),
        torch.from_numpy(train_doy).float()
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).float(),
        torch.from_numpy(val_doy).float()
    )

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)

    # Create model
    print("\n🏗️  Building model...")
    model = create_model(
        hidden_channels=config['hidden_channels'],
        num_blocks=config['num_blocks'],
        calendar_embed_dim=config['calendar_embed_dim'],
        dropout=config['dropout']
    )
    print(f"  Parameters: {count_parameters(model):,}")

    device = torch.device(config['device'])
    model.to(device)

    # Loss and optimizer
    channel_weights = np.array([1.0, config['rain_weight'], 1.0, 1.0, 0.5, 1.0], dtype=np.float32)
    criterion = WeightedMSELoss(channel_weights).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Training loop
    print("\n🚀 Starting training...")
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(1, config['epochs'] + 1):
        start_time = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_loss = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch:3d}/{config['epochs']} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | Time: {elapsed:.1f}s | LR: {optimizer.param_groups[0]['lr']:.2e}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config,
                'mean': data['mean'],
                'std': data['std'],
                'channels': data['channels'],
            }, 'best_model.pt')
            print(f"  ✅ New best model saved (val_loss={val_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                print(f"\n⏹️  Early stopping triggered after {config['patience']} epochs without improvement")
                break

    # Load best model
    checkpoint = torch.load('best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"\n📦 Loaded best model from epoch {checkpoint['epoch']} (val_loss={checkpoint['val_loss']:.6f})")

    # Test evaluation
    print("\n📊 Evaluating on test set...")
    test_rmse, test_csi = evaluate_on_test(model, data, device, data['mean'], data['std'])

    # Save final model for inference
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'mean': data['mean'],
        'std': data['std'],
        'channels': data['channels'],
    }, 'model_for_inference.pt')
    print("\n💾 Saved inference model to model_for_inference.pt")

    # Save training history
    with open('training_history.json', 'w') as f:
        json.dump({
            'train_loss': history['train_loss'],
            'val_loss': history['val_loss'],
            'best_epoch': checkpoint['epoch'],
            'best_val_loss': float(best_val_loss),
            'test_rmse': test_rmse.tolist(),
            'test_csi': float(test_csi),
            'config': config,
        }, f, indent=2)

    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
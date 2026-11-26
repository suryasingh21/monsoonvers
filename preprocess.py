"""
Data preprocessing pipeline for MonsoonVerse AI.
Loads NetCDF data, normalizes using stats.json, creates temporal sequences.
"""
import json
import numpy as np
import xarray as xr
from pathlib import Path
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class MonsoonPreprocessor:
    """Preprocesses the India climate dataset for training."""

    def __init__(self, data_path: str, stats_path: str):
        self.data_path = Path(data_path)
        self.stats_path = Path(stats_path)
        self.stats = self._load_stats()
        self.channels = self.stats['channels']
        self.mean = np.array(self.stats['mean'], dtype=np.float32)
        self.std = np.array(self.stats['std'], dtype=np.float32)

        # Grid info from contract
        self.lat = np.arange(6.5, 37.5 + 1e-9, 1.0)
        self.lon = np.arange(65.5, 100.5 + 1e-9, 1.0)
        self.nlat, self.nlon = 32, 36
        self.n_channels = 6

    def _load_stats(self) -> Dict:
        with open(self.stats_path, 'r') as f:
            return json.load(f)

    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load data from NetCDF.
        Returns:
            data: [T, 6, 32, 36] float32
            dates: [T] datetime64
        """
        print(f"Loading data from {self.data_path}...")
        ds = xr.open_dataset(self.data_path)

        # Data shape: [time, channel, lat, lon]
        data = ds['data'].values.astype(np.float32)  # [T, 6, 32, 36]
        dates = ds['time'].values

        print(f"  Data shape: {data.shape}")
        print(f"  Date range: {dates[0]} to {dates[-1]}")
        print(f"  Channels: {ds['channel'].values}")

        # Check for NaN/Inf
        nan_count = np.isnan(data).sum()
        inf_count = np.isinf(data).sum()
        print(f"  NaN count: {nan_count}, Inf count: {inf_count}")

        # Rain (tp) should never be negative - clip tiny negatives
        data[:, 1] = np.maximum(data[:, 1], 0.0)

        ds.close()
        return data, dates

    def normalize(self, data: np.ndarray) -> np.ndarray:
        """
        Normalize data using channel-wise mean/std.
        data: [T, 6, 32, 36] or [T, 6, 32, 36] or [B, 3, 6, 32, 36] etc.
        """
        # Reshape mean/std for broadcasting
        # data shape: [..., C, H, W]
        mean = self.mean.reshape(1, -1, 1, 1)
        std = self.std.reshape(1, -1, 1, 1)

        # Handle different input shapes
        if data.ndim == 5:  # [B, T, C, H, W]
            mean = mean.reshape(1, 1, -1, 1, 1)
            std = std.reshape(1, 1, -1, 1, 1)
        elif data.ndim == 4:  # [T, C, H, W] or [B, C, H, W]
            pass  # already correct
        elif data.ndim == 3:  # [C, H, W]
            mean = mean.reshape(-1, 1, 1)
            std = std.reshape(-1, 1, 1)

        normalized = (data - mean) / (std + 1e-8)
        return normalized.astype(np.float32)

    def denormalize(self, data: np.ndarray) -> np.ndarray:
        """Denormalize data back to physical units."""
        mean = self.mean.reshape(1, -1, 1, 1)
        std = self.std.reshape(1, -1, 1, 1)

        if data.ndim == 5:
            mean = mean.reshape(1, 1, -1, 1, 1)
            std = std.reshape(1, 1, -1, 1, 1)
        elif data.ndim == 3:
            mean = mean.reshape(-1, 1, 1)
            std = std.reshape(-1, 1, 1)

        return (data * std + mean).astype(np.float32)

    def create_sequences(self, data: np.ndarray,
                        input_days: int = 3,
                        target_days: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create temporal sequences for training.
        Input: [T, 6, 32, 36]
        Output: X [N, input_days, 6, 32, 36], y [N, target_days, 6, 32, 36]
        """
        T = data.shape[0]
        N = T - input_days - target_days + 1

        X = np.zeros((N, input_days, self.n_channels, self.nlat, self.nlon), dtype=np.float32)
        y = np.zeros((N, target_days, self.n_channels, self.nlat, self.nlon), dtype=np.float32)

        for i in range(N):
            X[i] = data[i:i+input_days]
            y[i] = data[i+input_days:i+input_days+target_days]

        print(f"Created {N} sequences: X{X.shape}, y{y.shape}")
        return X, y

    def split_chronological(self, X: np.ndarray, y: np.ndarray,
                           train_ratio: float = 0.8,
                           val_ratio: float = 0.1) -> Tuple:
        """
        Split data chronologically (no random shuffle).
        Returns: (X_train, y_train), (X_val, y_val), (X_test, y_test)
        """
        N = X.shape[0]
        train_end = int(N * train_ratio)
        val_end = int(N * (train_ratio + val_ratio))

        X_train, y_train = X[:train_end], y[:train_end]
        X_val, y_val = X[train_end:val_end], y[train_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]

        print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def compute_climatology(self, data: np.ndarray, dates: np.ndarray) -> np.ndarray:
        """
        Compute daily climatology (366 days for leap years).
        Returns: [366, 6, 32, 36]
        """
        # Convert numpy datetime64 to day-of-year indices
        # Handle both datetime64 and datetime objects
        if dates.dtype.kind == 'M':  # datetime64
            # Convert to datetime objects
            dates_py = dates.astype('datetime64[D]').astype(object)
            date_objs = [d for d in dates_py]
        else:
            date_objs = dates

        from datetime import date

        def doy_index(d: date) -> int:
            ref = date(2000, d.month, d.day)  # 2000 is leap year
            return (ref - date(2000, 1, 1)).days

        idx = np.array([doy_index(d) for d in date_objs])

        clim = np.zeros((366, *data.shape[1:]), dtype=np.float32)
        cnt = np.zeros(366, dtype=np.int32)

        for i, k in enumerate(idx):
            clim[k] += data[i]
            cnt[k] += 1

        clim = clim / np.maximum(cnt[:, None, None, None], 1)

        # Smooth with 15-day running mean
        smooth_days = 15
        h = smooth_days // 2
        clim_smooth = np.zeros_like(clim)
        for k in range(366):
            indices = [(k + o) % 366 for o in range(-h, h + 1)]
            clim_smooth[k] = np.mean(clim[indices], axis=0)

        return clim_smooth

    def get_static_fields(self) -> np.ndarray:
        """Load static fields (land_sea_mask, orography_m) from NetCDF."""
        ds = xr.open_dataset(self.data_path)
        static = ds['static'].values.astype(np.float32)  # [2, 32, 36]
        ds.close()
        return static

    def prepare_training_data(self,
                             train_ratio: float = 0.8,
                             val_ratio: float = 0.1,
                             input_days: int = 3,
                             target_days: int = 1) -> Dict:
        """
        Full preprocessing pipeline.
        Returns dict with all splits and metadata.
        """
        # Load raw data
        data, dates = self.load_data()

        # Normalize
        data_norm = self.normalize(data)

        # Create sequences
        X, y = self.create_sequences(data_norm, input_days, target_days)

        # Chronological split
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = self.split_chronological(
            X, y, train_ratio, val_ratio
        )

        # Compute climatology for baseline
        clim = self.compute_climatology(data, dates)
        clim_norm = self.normalize(clim)

        # Get static fields
        static = self.get_static_fields()

        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test,
            'climatology': clim,
            'climatology_norm': clim_norm,
            'static': static,
            'dates': dates,
            'mean': self.mean,
            'std': self.std,
            'lat': self.lat,
            'lon': self.lon,
            'channels': self.channels
        }

    def save_preprocessed(self, data_dict: Dict, out_path: str):
        """Save preprocessed data to NPZ."""
        np.savez_compressed(out_path, **data_dict)
        print(f"Saved preprocessed data to {out_path}")


def main():
    """Run preprocessing and save."""
    preprocessor = MonsoonPreprocessor(
        data_path='/Users/suryagautam/MonsoonVerse/india_climate_train.nc',
        stats_path='/Users/suryagautam/MonsoonVerse/stats.json'
    )

    data_dict = preprocessor.prepare_training_data()
    preprocessor.save_preprocessed(data_dict, '/Users/suryagautam/MonsoonVerse/preprocessed_data.npz')

    # Print summary
    print("\n=== Preprocessing Summary ===")
    for key, val in data_dict.items():
        if isinstance(val, np.ndarray):
            print(f"  {key}: {val.shape} {val.dtype}")
        elif key in ['mean', 'std', 'lat', 'lon', 'channels']:
            print(f"  {key}: {val}")
        else:
            print(f"  {key}: {type(val)}")


if __name__ == '__main__':
    main()
"""
Deep learning model for MonsoonVerse AI.
Residual CNN with calendar conditioning for spatiotemporal forecasting.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class ResidualBlock(nn.Module):
    """Residual block with two conv layers."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out


class CalendarEmbedding(nn.Module):
    """Embeds day-of-year sin/cos into spatial feature map."""

    def __init__(self, embed_dim: int, height: int, width: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.height = height
        self.width = width

        # MLP to process [sin, cos] -> embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(2, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, doy_sincos: torch.Tensor) -> torch.Tensor:
        """
        doy_sincos: [B, 2] or [2]
        Returns: [B, embed_dim, H, W]
        """
        if doy_sincos.dim() == 1:
            doy_sincos = doy_sincos.unsqueeze(0)  # [1, 2]

        B = doy_sincos.shape[0]
        embed = self.mlp(doy_sincos)  # [B, embed_dim]
        # Expand to spatial dimensions
        embed = embed.unsqueeze(-1).unsqueeze(-1)  # [B, embed_dim, 1, 1]
        embed = embed.expand(B, self.embed_dim, self.height, self.width)
        return embed


class MonsoonModel(nn.Module):
    """
    Residual CNN for next-day weather prediction.

    Input: [B, 3, 6, 32, 36] - 3 days of 6 channels
    Calendar: [B, 2] - sin/cos of day-of-year for last input day
    Output: [B, 6, 32, 36] - next day prediction (residual)
    """

    def __init__(
        self,
        in_channels: int = 6,
        history_days: int = 3,
        hidden_channels: int = 64,
        num_blocks: int = 8,
        calendar_embed_dim: int = 16,
        height: int = 32,
        width: int = 36,
        dropout: float = 0.1
    ):
        super().__init__()

        self.in_channels = in_channels
        self.history_days = history_days
        self.hidden_channels = hidden_channels
        self.height = height
        self.width = width

        # Input projection: [B, 3*6, H, W] -> [B, hidden_channels, H, W]
        self.input_proj = nn.Sequential(
            nn.Conv2d(history_days * in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )

        # Calendar embedding
        self.calendar_embed = CalendarEmbedding(calendar_embed_dim, height, width)

        # Residual blocks
        block_channels = hidden_channels + calendar_embed_dim
        self.blocks = nn.ModuleList([
            ResidualBlock(block_channels) for _ in range(num_blocks)
        ])

        # Output projection: predict residual for each channel
        self.output_proj = nn.Sequential(
            nn.Conv2d(block_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_channels, in_channels, 3, padding=1, bias=True)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, doy_sincos: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, 6, 32, 36] - 3 days of weather data (normalized)
        doy_sincos: [B, 2] - sin/cos of day-of-year
        Returns: [B, 6, 32, 36] - predicted NEXT day (normalized, residual)
        """
        B, T, C, H, W = x.shape
        assert T == self.history_days and C == self.in_channels

        # Flatten time and channel dimensions: [B, 3*6, H, W]
        x = x.view(B, T * C, H, W)

        # Input projection
        x = self.input_proj(x)  # [B, hidden_channels, H, W]

        # Calendar embedding
        cal_embed = self.calendar_embed(doy_sincos)  # [B, calendar_embed_dim, H, W]

        # Concatenate
        x = torch.cat([x, cal_embed], dim=1)  # [B, hidden + cal_dim, H, W]

        # Residual blocks
        for block in self.blocks:
            x = block(x)

        # Output projection - predicts residual (next_day - last_input_day)
        residual = self.output_proj(x)  # [B, 6, H, W]

        return residual


class MonsoonForecaster:
    """Wrapper for autoregressive forecasting."""

    def __init__(self, model: MonsoonModel, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def predict_next(self, init_states: torch.Tensor, doy_sincos: torch.Tensor) -> torch.Tensor:
        """
        Predict next single day.
        init_states: [B, 3, 6, 32, 36] (normalized)
        doy_sincos: [B, 2]
        Returns: [B, 6, 32, 36] (normalized) - the predicted next day
        """
        residual = self.model(init_states, doy_sincos)
        # Next day = last input day + residual
        next_day = init_states[:, -1] + residual
        return next_day

    @torch.no_grad()
    def predict_rollout(
        self,
        init_states: torch.Tensor,
        doy_sincos: torch.Tensor,
        steps: int,
        perturbation: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Autoregressive multi-step forecasting.
        init_states: [B, 3, 6, 32, 36] (normalized)
        doy_sincos: [B, 2] - for the LAST input day
        steps: number of forecast steps
        perturbation: [B, 6, 32, 36] or None - physical delta added to last input day
        Returns: [B, steps, 6, 32, 36] (normalized)
        """
        B = init_states.shape[0]

        # Apply perturbation if provided (assumed to be in normalized space)
        # The perturbation comes in physical units from API, so we need to handle that
        # For now, assume perturbation is already normalized
        current_states = init_states.clone()

        if perturbation is not None:
            current_states[:, -1] = current_states[:, -1] + perturbation

        # Track current day-of-year
        # doy_sincos is for the last input day
        # We need to increment day-of-year for each step
        current_doy = doy_sincos.clone()

        rollout = []

        for step in range(steps):
            # Predict next day
            next_day = self.predict_next(current_states, current_doy)
            rollout.append(next_day)

            # Update states: shift and add new day
            current_states = torch.cat([current_states[:, 1:], next_day.unsqueeze(1)], dim=1)

            # Update day-of-year: increment by 1 day
            # Convert sin/cos to angle, add 2π/365, convert back
            angle = torch.atan2(current_doy[:, 0], current_doy[:, 1])  # [-π, π]
            angle = angle + 2 * torch.pi / 365.0
            current_doy = torch.stack([torch.sin(angle), torch.cos(angle)], dim=1)

        return torch.stack(rollout, dim=1)  # [B, steps, 6, H, W]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_model(
    hidden_channels: int = 64,
    num_blocks: int = 8,
    calendar_embed_dim: int = 16,
    dropout: float = 0.1
) -> MonsoonModel:
    """Factory function to create model with standard config."""
    return MonsoonModel(
        in_channels=6,
        history_days=3,
        hidden_channels=hidden_channels,
        num_blocks=num_blocks,
        calendar_embed_dim=calendar_embed_dim,
        height=32,
        width=36,
        dropout=dropout
    )


def test_model():
    """Test model forward pass."""
    device = torch.device('cpu')
    model = create_model()
    model.to(device)

    print(f"Model parameters: {count_parameters(model):,}")

    # Test input
    B = 2
    x = torch.randn(B, 3, 6, 32, 36)
    doy = torch.tensor([[0.5, -0.8], [0.1, 0.9]], dtype=torch.float32)

    # Forward pass
    residual = model(x, doy)
    print(f"Input shape: {x.shape}")
    print(f"DOY shape: {doy.shape}")
    print(f"Residual output shape: {residual.shape}")

    # Test forecaster
    forecaster = MonsoonForecaster(model, device)
    rollout = forecaster.predict_rollout(x, doy, steps=10)
    print(f"Rollout shape: {rollout.shape}")

    # Test with perturbation
    pert = torch.randn(B, 6, 32, 36) * 0.1
    rollout_pert = forecaster.predict_rollout(x, doy, steps=10, perturbation=pert)
    print(f"Rollout with perturbation shape: {rollout_pert.shape}")

    print("\n✅ Model test passed!")


if __name__ == '__main__':
    test_model()
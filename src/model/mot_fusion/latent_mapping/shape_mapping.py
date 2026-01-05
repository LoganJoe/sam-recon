"""
ShapeLatentMapping: Maps shape tokens to model dimension.

latent_mapping pattern with:
- Input projection from shape channels to model dimension
- 3D positional embedding for the voxel grid
- Optional downsampling for efficiency (4096 -> 1024 tokens)

Note: Output projection is handled by ShapeDecoder.
"""

from typing import Literal

import torch
import torch.nn as nn

from ...common.norm import LayerNorm32


class ShapeLatentMapping(nn.Module):
    """
    Maps shape tokens to model dimension.

    The shape tokens come from a 16x16x16 voxel grid (4096 tokens).
    For efficiency, we can optionally downsample to a smaller grid
    during processing. Output projection is handled by ShapeDecoder.
    """

    def __init__(
        self,
        in_channels: int = 8,
        model_channels: int = 768,
        num_tokens: int = 4096,
        downsample: int = 1,
        downsample_method: Literal["conv3d", "avg_pool", "learned"] = "conv3d",
    ):
        """
        Initialize ShapeLatentMapping.

        Args:
            in_channels: Input shape token channels (default: 8)
            model_channels: Model hidden dimension (default: 768)
            num_tokens: Number of shape tokens (default: 4096 = 16^3)
            downsample: Downsampling factor (1 = no downsampling, 2 = 8x reduction)
            downsample_method: Method for downsampling
        """
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.num_tokens = num_tokens
        self.downsample = downsample
        self.downsample_method = downsample_method

        # Calculate grid size (assume cubic grid)
        self.grid_size = round(num_tokens ** (1 / 3))
        assert self.grid_size ** 3 == num_tokens, f"num_tokens must be a perfect cube, got {num_tokens}"

        # Downsampled grid size
        self.grid_size_down = self.grid_size // downsample
        self.num_tokens_down = self.grid_size_down ** 3

        # Input projection: (B, N, in_channels) -> (B, N, model_channels)
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.input_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)

        # 3D positional embedding
        self.pos_emb = nn.Parameter(
            torch.randn(1, num_tokens, model_channels) * 0.02
        )

        # Downsampling layers
        if downsample > 1:
            if downsample_method == "conv3d":
                self.downsample_layer = nn.Conv3d(
                    model_channels,
                    model_channels,
                    kernel_size=downsample,
                    stride=downsample,
                )
            elif downsample_method == "avg_pool":
                self.downsample_layer = nn.AvgPool3d(
                    kernel_size=downsample,
                    stride=downsample,
                )
            elif downsample_method == "learned":
                # Learned downsampling with intermediate features
                self.downsample_layer = nn.Sequential(
                    nn.Conv3d(model_channels, model_channels, kernel_size=3, padding=1),
                    nn.GELU(approximate="tanh"),
                    nn.Conv3d(model_channels, model_channels, kernel_size=downsample, stride=downsample),
                )
            else:
                raise ValueError(f"Unknown downsample_method: {downsample_method}")

            # Downsampled positional embedding
            self.pos_emb_down = nn.Parameter(
                torch.randn(1, self.num_tokens_down, model_channels) * 0.02
            )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)

    def _reshape_to_3d(self, x: torch.Tensor, grid_size: int) -> torch.Tensor:
        """Reshape (B, N, D) -> (B, D, H, W, D) for 3D convolutions."""
        B, N, D = x.shape
        return x.reshape(B, grid_size, grid_size, grid_size, D).permute(0, 4, 1, 2, 3)

    def _reshape_to_flat(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape (B, D, H, W, D) -> (B, N, D) after 3D convolutions."""
        B, D, H, W, Dz = x.shape
        return x.permute(0, 2, 3, 4, 1).reshape(B, H * W * Dz, D)

    def to_model_dim(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project shape tokens to model dimension with optional downsampling.

        Args:
            x: (B, N, in_channels) or (B, V, N, in_channels) input shape tokens

        Returns:
            (B, N', model_channels) or (B, V, N', model_channels) projected tokens
            where N' = N if no downsampling, else N' = N / downsample^3
        """
        # Handle multi-view input
        if x.dim() == 4:
            B, V, N, C = x.shape
            x = x.reshape(B * V, N, C)
            multi_view = True
        else:
            multi_view = False
            B = x.shape[0]
            V = 1

        x = self.input_proj(x)
        x = x + self.pos_emb
        x = self.input_norm(x)

        # Optional downsampling
        if self.downsample > 1:
            x = self._reshape_to_3d(x, self.grid_size)  # (B*V, D, H, W, Dz)
            x = self.downsample_layer(x)
            x = self._reshape_to_flat(x)  # (B*V, N', D)
            # Add downsampled positional embedding
            x = x + self.pos_emb_down

        # Reshape back to multi-view if needed
        if multi_view:
            x = x.reshape(B, V, -1, self.model_channels)

        return x

    @property
    def output_num_tokens(self) -> int:
        """Return the number of tokens after downsampling."""
        return self.num_tokens_down if self.downsample > 1 else self.num_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for to_model_dim for consistency."""
        return self.to_model_dim(x)

"""
ShapeDecoder: Decodes model features back to shape tokens.

Converts from model dimension (D) to shape token dimension (8).
"""

from typing import Literal

import torch
import torch.nn as nn

from ..common.norm import LayerNorm32


class ShapeDecoder(nn.Module):
    """
    Decodes model features to shape token outputs.

    Takes global shape features from the fusion stage and produces
    the final shape token predictions.
    """

    def __init__(
        self,
        model_channels: int = 768,
        out_channels: int = 8,
        num_tokens: int = 4096,
        hidden_channels: int = None,
        num_layers: int = 2,
        use_3d_upsample: bool = False,
        upsample_factor: int = 1,
    ):
        """
        Initialize ShapeDecoder.

        Args:
            model_channels: Input model dimension
            out_channels: Output shape token channels (default: 8)
            num_tokens: Number of output tokens (default: 4096)
            hidden_channels: Hidden dimension (default: model_channels)
            num_layers: Number of MLP layers
            use_3d_upsample: Whether to use 3D convolution for upsampling
            upsample_factor: Upsampling factor if tokens are downsampled
        """
        super().__init__()

        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_tokens = num_tokens
        self.hidden_channels = hidden_channels or model_channels
        self.use_3d_upsample = use_3d_upsample
        self.upsample_factor = upsample_factor

        # Grid size for 3D operations
        self.grid_size = round(num_tokens ** (1 / 3))

        # Build decoder layers
        layers = []
        in_dim = model_channels

        for i in range(num_layers - 1):
            layers.extend([
                LayerNorm32(in_dim, elementwise_affine=True, eps=1e-6),
                nn.Linear(in_dim, self.hidden_channels),
                nn.GELU(approximate="tanh"),
            ])
            in_dim = self.hidden_channels

        # Final layer
        layers.extend([
            LayerNorm32(in_dim, elementwise_affine=True, eps=1e-6),
            nn.Linear(in_dim, out_channels),
        ])

        self.decoder = nn.Sequential(*layers)

        # Optional 3D upsampling
        if use_3d_upsample and upsample_factor > 1:
            self.upsample = nn.ConvTranspose3d(
                out_channels,
                out_channels,
                kernel_size=upsample_factor,
                stride=upsample_factor,
            )
        else:
            self.upsample = None

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode model features to shape tokens.

        Args:
            x: (B, N, D) or (B, V, N, D) model features

        Returns:
            (B, num_tokens, out_channels) or (B, V, num_tokens, out_channels) shape tokens
        """
        # Handle multi-view input
        if x.dim() == 4:
            B, V, N, D = x.shape
            x = x.reshape(B * V, N, D)
            multi_view = True
        else:
            multi_view = False
            B = x.shape[0]
            V = 1

        # Decode
        x = self.decoder(x)  # (B*V, N, out_channels)

        # Optional 3D upsampling
        if self.upsample is not None:
            grid_size_in = round(x.shape[1] ** (1 / 3))
            x = x.reshape(B * V, grid_size_in, grid_size_in, grid_size_in, self.out_channels)
            x = x.permute(0, 4, 1, 2, 3)  # (B*V, C, H, W, D)
            x = self.upsample(x)
            x = x.permute(0, 2, 3, 4, 1)  # (B*V, H, W, D, C)
            x = x.reshape(B * V, -1, self.out_channels)

        # Reshape back for multi-view
        if multi_view:
            x = x.reshape(B, V, -1, self.out_channels)

        return x


class ShapeDecoderWithResidual(nn.Module):
    """
    Shape decoder with residual connection to input.

    Useful when the model is learning to refine existing shape tokens
    rather than generating from scratch.
    """

    def __init__(
        self,
        model_channels: int = 768,
        shape_channels: int = 8,
        num_tokens: int = 4096,
        hidden_channels: int = None,
        num_layers: int = 2,
        residual_scale: float = 0.1,
    ):
        """
        Initialize ShapeDecoderWithResidual.

        Args:
            model_channels: Input model dimension
            shape_channels: Shape token channels
            num_tokens: Number of tokens
            hidden_channels: Hidden dimension
            num_layers: Number of MLP layers
            residual_scale: Scale factor for residual
        """
        super().__init__()

        self.shape_channels = shape_channels
        self.residual_scale = residual_scale

        # Main decoder
        self.decoder = ShapeDecoder(
            model_channels=model_channels,
            out_channels=shape_channels,
            num_tokens=num_tokens,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
        )

        # Learnable residual scale
        self.residual_gate = nn.Parameter(torch.ones(1) * residual_scale)

    def forward(
        self,
        x: torch.Tensor,
        input_shape: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Decode with optional residual connection.

        Args:
            x: (B, N, D) model features
            input_shape: (B, N, shape_channels) optional input to add as residual

        Returns:
            (B, N, shape_channels) output shape tokens
        """
        delta = self.decoder(x)

        if input_shape is not None:
            # Add scaled residual
            return input_shape + self.residual_gate * delta
        else:
            return delta

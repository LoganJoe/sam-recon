"""
Camera and positional embedders for multi-view fusion.

CameraEncoder: Encodes camera poses (4x4 matrices) into conditioning features.
Uses Fourier embedding similar to TimestepEmbedder from sam3d_objects.
"""

import math
from typing import Literal, Optional

import torch
import torch.nn as nn

from ...common.norm import LayerNorm32


class FourierEmbedding(nn.Module):
    """
    Sinusoidal Fourier embedding for continuous values.

    Similar to TimestepEmbedder but handles arbitrary input dimensions.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        max_period: float = 10000.0,
    ):
        """
        Initialize FourierEmbedding.

        Args:
            in_channels: Number of input channels
            embed_dim: Output embedding dimension (per input channel)
            max_period: Controls minimum frequency of embeddings
        """
        super().__init__()
        self.in_channels = in_channels
        # Ensure embed_dim is even
        self.embed_dim = embed_dim if embed_dim % 2 == 0 else embed_dim + 1
        self.max_period = max_period

        # Precompute frequencies
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / max(half, 1)
        )
        self.register_buffer("freqs", freqs)

        # Store actual output size
        self.output_size = in_channels * self.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Create Fourier embeddings for input values.

        Args:
            x: (..., in_channels) input values

        Returns:
            (..., output_size) Fourier embeddings
        """
        # Get input shape
        *batch_dims, C = x.shape
        assert C == self.in_channels, f"Expected {self.in_channels} channels, got {C}"

        # Flatten batch dims for processing
        x_flat = x.reshape(-1, C)  # (N, C)
        N = x_flat.shape[0]

        # Compute embeddings for each channel
        embeddings = []
        for i in range(C):
            t = x_flat[:, i:i+1].float()  # (N, 1)
            args = t * self.freqs.unsqueeze(0)  # (N, half)
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # (N, embed_dim)
            embeddings.append(emb)

        # Concatenate all channel embeddings
        out = torch.cat(embeddings, dim=-1)  # (N, C * embed_dim)

        # Reshape back to original batch dims
        out = out.reshape(*batch_dims, self.output_size)

        return out


class CameraEncoder(nn.Module):
    """
    Encodes camera pose (4x4 matrix) into conditioning features.

    Uses Fourier embedding for the pose elements, combined with an MLP.
    The output can be used as conditioning for cross-attention in the
    transformer blocks.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        frequency_embedding_size: int = 256,
        encoder_type: Literal["fourier", "mlp", "hybrid"] = "fourier",
    ):
        """
        Initialize CameraEncoder.

        Args:
            hidden_size: Output feature dimension
            frequency_embedding_size: Size of Fourier embedding per element
            encoder_type: Type of encoding to use
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.frequency_embedding_size = frequency_embedding_size
        self.encoder_type = encoder_type

        # Camera pose has 16 elements (4x4 matrix)
        # But we can be smarter and encode rotation (9) and translation (3) separately
        self.rotation_dim = 9  # 3x3 rotation matrix
        self.translation_dim = 3  # Translation vector

        if encoder_type == "fourier":
            # Fourier embedding for rotation and translation
            self.rotation_fourier = FourierEmbedding(
                in_channels=self.rotation_dim,
                embed_dim=max(2, frequency_embedding_size // self.rotation_dim),
            )
            self.translation_fourier = FourierEmbedding(
                in_channels=self.translation_dim,
                embed_dim=max(2, frequency_embedding_size // self.translation_dim),
            )

            # Get actual embedding sizes from the FourierEmbedding modules
            rot_emb_size = self.rotation_fourier.output_size
            trans_emb_size = self.translation_fourier.output_size

            # MLP to combine and project
            self.mlp = nn.Sequential(
                nn.Linear(rot_emb_size + trans_emb_size, hidden_size),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_size, hidden_size),
            )

        elif encoder_type == "mlp":
            # Simple MLP on flattened pose
            self.mlp = nn.Sequential(
                nn.Linear(16, hidden_size),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_size, hidden_size),
            )

        elif encoder_type == "hybrid":
            # Hybrid: MLP on raw pose + Fourier on key elements
            self.pose_mlp = nn.Sequential(
                nn.Linear(16, hidden_size),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_size, hidden_size // 2),
            )

            # Fourier on translation (most important for view-dependent effects)
            self.translation_fourier = FourierEmbedding(
                in_channels=self.translation_dim,
                embed_dim=max(2, frequency_embedding_size // self.translation_dim),
            )
            trans_emb_size = self.translation_fourier.output_size

            self.fourier_mlp = nn.Sequential(
                nn.Linear(trans_emb_size, hidden_size // 2),
                nn.GELU(approximate="tanh"),
            )

            self.combine = nn.Linear(hidden_size, hidden_size)

        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        self.norm = LayerNorm32(hidden_size, elementwise_affine=True, eps=1e-6)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _extract_rt(self, camera_poses: torch.Tensor) -> tuple:
        """
        Extract rotation matrix and translation from camera poses.

        Args:
            camera_poses: (..., 4, 4) camera-to-world matrices

        Returns:
            Tuple of (rotation, translation):
                - rotation: (..., 9) flattened 3x3 rotation
                - translation: (..., 3) translation vector
        """
        rotation = camera_poses[..., :3, :3].reshape(*camera_poses.shape[:-2], 9)
        translation = camera_poses[..., :3, 3]
        return rotation, translation

    def forward(self, camera_poses: torch.Tensor) -> torch.Tensor:
        """
        Encode camera poses into conditioning features.

        Args:
            camera_poses: (B, V, 4, 4) camera-to-world matrices

        Returns:
            (B, V, hidden_size) camera conditioning features
        """
        B, V = camera_poses.shape[:2]

        if self.encoder_type == "fourier":
            rotation, translation = self._extract_rt(camera_poses)

            # Fourier embed rotation and translation
            rot_emb = self.rotation_fourier(rotation)  # (B, V, rot_emb_size)
            trans_emb = self.translation_fourier(translation)  # (B, V, trans_emb_size)

            # Combine and project
            combined = torch.cat([rot_emb, trans_emb], dim=-1)
            out = self.mlp(combined)

        elif self.encoder_type == "mlp":
            poses_flat = camera_poses.reshape(B, V, 16)
            out = self.mlp(poses_flat)

        elif self.encoder_type == "hybrid":
            poses_flat = camera_poses.reshape(B, V, 16)
            _, translation = self._extract_rt(camera_poses)

            pose_feat = self.pose_mlp(poses_flat)
            trans_emb = self.translation_fourier(translation)
            trans_feat = self.fourier_mlp(trans_emb)

            combined = torch.cat([pose_feat, trans_feat], dim=-1)
            out = self.combine(combined)

        out = self.norm(out)
        return out


class ViewPositionalEmbedding(nn.Module):
    """
    Learnable positional embedding for views.

    Can be used to distinguish between different views in the multi-view
    fusion process.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        max_views: int = 16,
    ):
        """
        Initialize ViewPositionalEmbedding.

        Args:
            hidden_size: Embedding dimension
            max_views: Maximum number of views to support
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.max_views = max_views

        self.view_emb = nn.Parameter(
            torch.randn(1, max_views, hidden_size) * 0.02
        )

    def forward(self, x: torch.Tensor, num_views: Optional[int] = None) -> torch.Tensor:
        """
        Add view positional embedding.

        Args:
            x: (B, V, ..., D) input tensor
            num_views: Number of views (default: infer from x.shape[1])

        Returns:
            (B, V, ..., D) tensor with view embedding added
        """
        V = num_views or x.shape[1]
        view_emb = self.view_emb[:, :V, ...]

        # Handle different tensor shapes
        if x.dim() == 3:
            # (B, V, D)
            return x + view_emb
        elif x.dim() == 4:
            # (B, V, N, D) - add view embedding to each token
            return x + view_emb.unsqueeze(2)
        else:
            raise ValueError(f"Unexpected tensor dimension: {x.dim()}")

"""
LayoutDecoder: Decodes model features to pose parameters (RTS).

Outputs:
- Rotation: 6D continuous representation
- Translation: 3D vector
- Scale: 3D vector
"""

from typing import Dict, Literal

import torch
import torch.nn as nn

from ..common.norm import LayerNorm32


class LayoutDecoder(nn.Module):
    """
    Decodes model features to layout (pose) outputs.

    Produces rotation (6D), translation (3D), and scale (3D) predictions.
    Uses separate heads for each component to allow for different
    processing needs.
    """

    def __init__(
        self,
        model_channels: int = 768,
        hidden_channels: int = None,
        rotation_repr: Literal["6d", "quaternion", "euler"] = "6d",
        predict_trans_scale: bool = True,
    ):
        """
        Initialize LayoutDecoder.

        Args:
            model_channels: Input model dimension
            hidden_channels: Hidden dimension for heads
            rotation_repr: Rotation representation type
            predict_trans_scale: Whether to predict trans_scale (scalar)
        """
        super().__init__()

        self.model_channels = model_channels
        self.hidden_channels = hidden_channels or model_channels // 2
        self.rotation_repr = rotation_repr
        self.predict_trans_scale = predict_trans_scale

        # Determine rotation output dimension
        if rotation_repr == "6d":
            self.rotation_dim = 6
        elif rotation_repr == "quaternion":
            self.rotation_dim = 4
        elif rotation_repr == "euler":
            self.rotation_dim = 3
        else:
            raise ValueError(f"Unknown rotation_repr: {rotation_repr}")

        # Shared feature processing
        self.shared_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)
        self.shared_proj = nn.Sequential(
            nn.Linear(model_channels, self.hidden_channels),
            nn.GELU(approximate="tanh"),
        )

        # Rotation head (6D continuous representation for better learning)
        self.rotation_head = nn.Sequential(
            LayerNorm32(self.hidden_channels, elementwise_affine=True, eps=1e-6),
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.hidden_channels, self.rotation_dim),
        )

        # Translation head
        self.translation_head = nn.Sequential(
            LayerNorm32(self.hidden_channels, elementwise_affine=True, eps=1e-6),
            nn.Linear(self.hidden_channels, self.hidden_channels // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.hidden_channels // 2, 3),
        )

        # Scale head
        self.scale_head = nn.Sequential(
            LayerNorm32(self.hidden_channels, elementwise_affine=True, eps=1e-6),
            nn.Linear(self.hidden_channels, self.hidden_channels // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.hidden_channels // 2, 3),
        )

        # Trans scale head (optional)
        if predict_trans_scale:
            self.trans_scale_head = nn.Sequential(
                LayerNorm32(self.hidden_channels, elementwise_affine=True, eps=1e-6),
                nn.Linear(self.hidden_channels, self.hidden_channels // 4),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.hidden_channels // 4, 1),
            )
        else:
            self.trans_scale_head = None

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Initialize final layers to small values for stability
        nn.init.zeros_(self.rotation_head[-1].weight)
        nn.init.zeros_(self.translation_head[-1].weight)
        nn.init.zeros_(self.scale_head[-1].weight)
        if self.trans_scale_head is not None:
            nn.init.zeros_(self.trans_scale_head[-1].weight)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Decode model features to layout components.

        Args:
            x: (B, D) or (B, V, D) layout features

        Returns:
            Dictionary with:
                - rotation: (B, rotation_dim) or (B, V, rotation_dim)
                - translation: (B, 3) or (B, V, 3)
                - scale: (B, 3) or (B, V, 3)
                - trans_scale: (B, 1) or (B, V, 1) (if predict_trans_scale)
        """
        # Shared processing
        h = self.shared_norm(x)
        h = self.shared_proj(h)

        # Decode each component
        outputs = {
            "rotation": self.rotation_head(h),
            "translation": self.translation_head(h),
            "scale": self.scale_head(h),
        }

        if self.trans_scale_head is not None:
            outputs["trans_scale"] = self.trans_scale_head(h)

        return outputs

    def forward_as_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode and concatenate all components into a single tensor.

        Args:
            x: (B, D) or (B, V, D) layout features

        Returns:
            (B, 13) or (B, V, 13) concatenated layout (6+3+3+1)
        """
        outputs = self.forward(x)
        parts = [outputs["rotation"], outputs["translation"], outputs["scale"]]
        if "trans_scale" in outputs:
            parts.append(outputs["trans_scale"])
        return torch.cat(parts, dim=-1)


class LayoutDecoderWithConfidence(nn.Module):
    """
    Layout decoder that also predicts per-view confidence.

    Used for multi-view fusion where we need to weight predictions
    from different views.
    """

    def __init__(
        self,
        model_channels: int = 768,
        hidden_channels: int = None,
        rotation_repr: Literal["6d", "quaternion", "euler"] = "6d",
        predict_trans_scale: bool = True,
    ):
        """
        Initialize LayoutDecoderWithConfidence.

        Args:
            model_channels: Input model dimension
            hidden_channels: Hidden dimension for heads
            rotation_repr: Rotation representation type
            predict_trans_scale: Whether to predict trans_scale
        """
        super().__init__()

        self.layout_decoder = LayoutDecoder(
            model_channels=model_channels,
            hidden_channels=hidden_channels,
            rotation_repr=rotation_repr,
            predict_trans_scale=predict_trans_scale,
        )

        # Confidence head
        h_dim = hidden_channels or model_channels // 2
        self.confidence_head = nn.Sequential(
            LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6),
            nn.Linear(model_channels, h_dim // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(h_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_confidence: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Decode model features to layout components with confidence.

        Args:
            x: (B, D) or (B, V, D) layout features
            return_confidence: Whether to include confidence in output

        Returns:
            Dictionary with layout components and optional confidence
        """
        outputs = self.layout_decoder(x)

        if return_confidence:
            outputs["confidence"] = self.confidence_head(x)

        return outputs


def orthogonalize_rotation_6d(rot6d: torch.Tensor) -> torch.Tensor:
    """
    Orthogonalize 6D rotation representation using Gram-Schmidt.

    Args:
        rot6d: (..., 6) 6D rotation representation (two column vectors)

    Returns:
        (..., 6) orthogonalized 6D representation
    """
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]

    # Normalize first column
    b1 = a1 / (torch.norm(a1, dim=-1, keepdim=True) + 1e-8)

    # Gram-Schmidt: orthogonalize second column w.r.t. first
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = b2 / (torch.norm(b2, dim=-1, keepdim=True) + 1e-8)

    return torch.cat([b1, b2], dim=-1)


def rotation_6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to 3x3 rotation matrix.

    Args:
        rot6d: (..., 6) 6D rotation representation

    Returns:
        (..., 3, 3) rotation matrix
    """
    # Orthogonalize
    rot6d = orthogonalize_rotation_6d(rot6d)

    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]

    # Third column is cross product
    a3 = torch.cross(a1, a2, dim=-1)

    # Stack to form matrix
    return torch.stack([a1, a2, a3], dim=-1)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert 3x3 rotation matrix to 6D representation.

    Args:
        matrix: (..., 3, 3) rotation matrix

    Returns:
        (..., 6) 6D rotation representation
    """
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)

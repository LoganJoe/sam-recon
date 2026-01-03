"""
LayoutLatentMapping: Maps layout tokens (pose + properties) to/from model dimension.

Layout tokens contain:
- 6D rotation (6 dims)
- Translation (3 dims)
- Scale (3 dims)
- Trans scale (1 dim)
Total: 13 dimensions per view
"""

import torch
import torch.nn as nn

from ...common.norm import LayerNorm32


class LayoutLatentMapping(nn.Module):
    """
    Maps layout tokens (pose parameters) to/from model dimension.

    Layout tokens encode per-view pose information (rotation, translation, scale).
    Unlike shape tokens, layout tokens are single vectors per view, not grids.
    """

    def __init__(
        self,
        in_channels: int = 13,
        model_channels: int = 768,
        hidden_channels: int = None,
    ):
        """
        Initialize LayoutLatentMapping.

        Args:
            in_channels: Input layout token channels (default: 13)
                         - 6D rotation (6)
                         - translation (3)
                         - scale (3)
                         - trans_scale (1)
            model_channels: Model hidden dimension (default: 768)
            hidden_channels: Optional intermediate hidden dimension
        """
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.hidden_channels = hidden_channels or model_channels

        # Input projection with MLP for better expressiveness
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, self.hidden_channels),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.hidden_channels, model_channels),
        )
        self.input_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)

        # Learnable view embedding (optional, helps distinguish views)
        # This will be added if views are processed together
        self.max_views = 16  # Maximum number of views supported
        self.view_emb = nn.Parameter(
            torch.randn(1, self.max_views, model_channels) * 0.02
        )

        # Output projection - separate heads for rotation, translation, scale
        self.output_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)

        # Rotation: predict 6D continuous representation
        self.rotation_head = nn.Sequential(
            nn.Linear(model_channels, model_channels // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(model_channels // 2, 6),
        )

        # Translation: predict 3D translation
        self.translation_head = nn.Sequential(
            nn.Linear(model_channels, model_channels // 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(model_channels // 4, 3),
        )

        # Scale: predict 3D scale
        self.scale_head = nn.Sequential(
            nn.Linear(model_channels, model_channels // 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(model_channels // 4, 3),
        )

        # Trans scale: predict scalar
        self.trans_scale_head = nn.Sequential(
            nn.Linear(model_channels, model_channels // 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(model_channels // 4, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def to_model_dim(
        self,
        x: torch.Tensor,
        add_view_emb: bool = True,
    ) -> torch.Tensor:
        """
        Project layout tokens to model dimension.

        Args:
            x: (B, V, in_channels) or (B, in_channels) layout tokens
            add_view_emb: Whether to add view positional embedding

        Returns:
            (B, V, model_channels) or (B, model_channels) projected tokens
        """
        has_view_dim = x.dim() == 3

        # Input projection
        x = self.input_proj(x)
        x = self.input_norm(x)

        # Add view positional embedding
        if has_view_dim and add_view_emb:
            V = x.shape[1]
            x = x + self.view_emb[:, :V, :]

        return x

    def to_output_dim(self, x: torch.Tensor) -> dict:
        """
        Project from model dimension back to layout components.

        Args:
            x: (B, V, model_channels) or (B, model_channels) processed tokens

        Returns:
            Dictionary with:
                - rotation_6d: (B, V, 6) or (B, 6)
                - translation: (B, V, 3) or (B, 3)
                - scale: (B, V, 3) or (B, 3)
                - trans_scale: (B, V, 1) or (B, 1)
        """
        x = self.output_norm(x)

        return {
            "rotation_6d": self.rotation_head(x),
            "translation": self.translation_head(x),
            "scale": self.scale_head(x),
            "trans_scale": self.trans_scale_head(x),
        }

    def to_output_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project from model dimension back to concatenated layout tensor.

        Args:
            x: (B, V, model_channels) or (B, model_channels) processed tokens

        Returns:
            (B, V, 13) or (B, 13) concatenated layout tensor
        """
        outputs = self.to_output_dim(x)
        return torch.cat([
            outputs["rotation_6d"],
            outputs["translation"],
            outputs["scale"],
            outputs["trans_scale"],
        ], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for to_model_dim for consistency."""
        return self.to_model_dim(x)


class ConfidenceWeightedLayoutFusion(nn.Module):
    """
    Fuses per-view layout predictions using learned confidence weights.

    This module learns to predict a confidence score for each view,
    then uses these scores to compute a weighted average of the
    per-view pose predictions.
    """

    def __init__(
        self,
        model_channels: int = 768,
        num_heads: int = 4,
    ):
        """
        Initialize ConfidenceWeightedLayoutFusion.

        Args:
            model_channels: Model hidden dimension
            num_heads: Number of attention heads for confidence prediction
        """
        super().__init__()

        self.model_channels = model_channels

        # Confidence prediction head
        self.confidence_head = nn.Sequential(
            nn.Linear(model_channels, model_channels // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(model_channels // 2, 1),
        )

        # Cross-view attention for context
        self.cross_view_attn = nn.MultiheadAttention(
            embed_dim=model_channels,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)

    def forward(
        self,
        layout_features: torch.Tensor,
        view_mask: torch.Tensor = None,
    ) -> tuple:
        """
        Fuse per-view layout features using confidence weighting.

        Args:
            layout_features: (B, V, D) per-view layout features
            view_mask: (B, V) boolean mask indicating valid views

        Returns:
            Tuple of:
                - fused_features: (B, D) fused layout features
                - confidence_weights: (B, V) normalized confidence weights
        """
        B, V, D = layout_features.shape

        # Cross-view attention for context
        attn_out, _ = self.cross_view_attn(
            layout_features,
            layout_features,
            layout_features,
            key_padding_mask=~view_mask if view_mask is not None else None,
        )
        layout_features = self.norm(layout_features + attn_out)

        # Predict confidence for each view
        confidence_logits = self.confidence_head(layout_features).squeeze(-1)  # (B, V)

        # Apply mask if provided
        if view_mask is not None:
            confidence_logits = confidence_logits.masked_fill(~view_mask, float("-inf"))

        # Normalize to get weights
        confidence_weights = torch.softmax(confidence_logits, dim=-1)  # (B, V)

        # Weighted sum of features
        fused_features = torch.einsum("bv,bvd->bd", confidence_weights, layout_features)

        return fused_features, confidence_weights

"""
AttentionPoolingFusion: Simple cross-view fusion via attention pooling.

Uses learnable query tokens that attend to all view tokens through
single-layer cross-attention. This is simpler and more numerically stable
than the agent-token based fusion with multiple layers.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from ...common.norm import LayerNorm32


class AttentionPoolingFusion(nn.Module):
    """
    Cross-view fusion via attention pooling with learnable queries.

    Architecture:
    - Shape: Learnable query tokens (num_shape_tokens) attend to all view tokens
    - Layout: Single learnable query token attends to all view layout tokens

    This is more numerically stable than agent-token fusion because:
    1. Single cross-attention layer (vs multiple gather + self-attn layers)
    2. No iterative refinement that can compound numerical errors
    3. Direct query-to-key attention without intermediate representations
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        num_shape_tokens: int = 4096,
        qk_rms_norm: bool = True,
        qkv_bias: bool = True,
    ):
        """
        Initialize AttentionPoolingFusion.

        Args:
            channels: Hidden dimension
            num_heads: Number of attention heads
            num_shape_tokens: Number of output shape tokens
            qk_rms_norm: Whether to apply RMS norm to Q and K
            qkv_bias: Whether to use bias in QKV projections
        """
        super().__init__()

        self.channels = channels
        self.num_shape_tokens = num_shape_tokens

        # Learnable query tokens for shape (one per output position)
        self.shape_query = nn.Parameter(
            torch.randn(1, num_shape_tokens, channels) * 0.02
        )

        # Learnable query token for layout (single token)
        self.layout_query = nn.Parameter(
            torch.randn(1, 1, channels) * 0.02
        )

        # Cross-attention: query attends to all view tokens
        self.shape_attn = MultiHeadAttention(
            channels=channels,
            ctx_channels=channels,
            num_heads=num_heads,
            type="cross",
            qk_rms_norm=qk_rms_norm,
            qkv_bias=qkv_bias,
        )
        self.layout_attn = MultiHeadAttention(
            channels=channels,
            ctx_channels=channels,
            num_heads=num_heads,
            type="cross",
            qk_rms_norm=qk_rms_norm,
            qkv_bias=qkv_bias,
        )

        # Output norms
        self.shape_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.layout_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)

    def forward(
        self,
        shape_tokens: torch.Tensor,
        layout_tokens: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Fuse per-view tokens into global representations via attention pooling.

        Args:
            shape_tokens: (B, V, N, D) per-view shape tokens
            layout_tokens: (B, V, D) per-view layout tokens
            view_mask: (B, V) optional mask for valid views (not used in simple version)

        Returns:
            Dictionary with:
                - global_shape: (B, num_shape_tokens, D) global shape tokens
                - global_layout: (B, D) global layout features
                - layout_confidence: (B, V) uniform confidence weights
        """
        B, V, N, D = shape_tokens.shape

        # Flatten views for shape: (B, V, N, D) -> (B, V*N, D)
        shape_flat = shape_tokens.reshape(B, V * N, D)

        # Expand queries for batch
        shape_q = self.shape_query.expand(B, -1, -1)  # (B, num_shape_tokens, D)
        layout_q = self.layout_query.expand(B, -1, -1)  # (B, 1, D)

        # Cross-attention pooling for shape
        # Query: learnable tokens, Key/Value: all view shape tokens
        global_shape = self.shape_attn(shape_q, context=shape_flat)
        global_shape = self.shape_norm(global_shape)

        # Cross-attention pooling for layout
        # Query: single learnable token, Key/Value: all view layout tokens
        global_layout = self.layout_attn(layout_q, context=layout_tokens)
        global_layout = self.layout_norm(global_layout.squeeze(1))  # (B, D)

        # Uniform confidence (no learned weighting for simplicity/stability)
        layout_confidence = torch.ones(B, V, device=shape_tokens.device, dtype=shape_tokens.dtype) / V

        return {
            "global_shape": global_shape,
            "global_layout": global_layout,
            "layout_confidence": layout_confidence,
        }

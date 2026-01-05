"""
Cross-view fusion modules for aggregating multi-view information.

Provides efficient fusion of per-view shape and layout tokens into
global representations.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .blocks import FeedForwardNet
from ...common.norm import LayerNorm32



class CrossViewShapeFusion(nn.Module):
    """
    Fuses per-view shape tokens into global shape tokens using agent tokens.

    Architecture:
    1. Agent tokens gather information from all views via cross-attention
    2. Agent tokens process with self-attention + FFN
    3. Agent tokens are upsampled to full shape token count

    This is more efficient than full O((V*N)^2) attention when V*N is large.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_agent_tokens: int = 64,
        num_output_tokens: int = 4096,
        num_layers: int = 2,
        mlp_ratio: float = 4.0,
        qk_rms_norm: bool = True,
        qkv_bias: bool = True,
        use_checkpoint: bool = False,
    ):
        """
        Initialize CrossViewShapeFusion.

        Args:
            channels: Hidden dimension
            num_heads: Number of attention heads
            num_agent_tokens: Number of agent tokens (compressed representation)
            num_output_tokens: Number of output shape tokens (e.g., 4096)
            num_layers: Number of fusion layers
            mlp_ratio: MLP expansion ratio
            qk_rms_norm: Whether to apply RMS norm to Q and K
            qkv_bias: Whether to use bias in projections
            use_checkpoint: Whether to use gradient checkpointing
        """
        super().__init__()

        self.channels = channels
        self.num_heads = num_heads
        self.num_agent_tokens = num_agent_tokens
        self.num_output_tokens = num_output_tokens
        self.num_layers = num_layers
        self.use_checkpoint = use_checkpoint

        # Learnable agent tokens
        self.agent_tokens = nn.Parameter(
            torch.randn(1, num_agent_tokens, channels) * 0.02
        )

        # Gather layers: agents attend to view tokens
        self.gather_norms = nn.ModuleList([
            LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            for _ in range(num_layers)
        ])
        self.gather_attns = nn.ModuleList([
            MultiHeadAttention(
                channels=channels,
                ctx_channels=channels,
                num_heads=num_heads,
                type="cross",
                qkv_bias=qkv_bias,
                qk_rms_norm=qk_rms_norm,
            )
            for _ in range(num_layers)
        ])

        # Self-attention layers for agent processing
        self.self_norms = nn.ModuleList([
            LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            for _ in range(num_layers)
        ])
        self.self_attns = nn.ModuleList([
            MultiHeadAttention(
                channels=channels,
                num_heads=num_heads,
                type="self",
                qkv_bias=qkv_bias,
                qk_rms_norm=qk_rms_norm,
            )
            for _ in range(num_layers)
        ])

        # FFN layers
        self.ffn_norms = nn.ModuleList([
            LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            for _ in range(num_layers)
        ])
        self.ffns = nn.ModuleList([
            FeedForwardNet(channels, mlp_ratio=mlp_ratio)
            for _ in range(num_layers)
        ])

        # Upsampling from agent tokens to output tokens
        # Using cross-attention where output tokens attend to agent tokens
        self.output_tokens = nn.Parameter(
            torch.randn(1, num_output_tokens, channels) * 0.02
        )
        self.upsample_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.upsample_attn = MultiHeadAttention(
            channels=channels,
            ctx_channels=channels,
            num_heads=num_heads,
            type="cross",
            qkv_bias=qkv_bias,
            qk_rms_norm=qk_rms_norm,
        )
        self.output_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.output_ffn = FeedForwardNet(channels, mlp_ratio=mlp_ratio)

    def _forward_layer(
        self,
        agents: torch.Tensor,
        view_tokens: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        """Forward through one fusion layer."""
        # Gather from view tokens
        h = self.gather_norms[layer_idx](agents)
        h = self.gather_attns[layer_idx](h, context=view_tokens)
        agents = agents + h

        # Self-attention among agents
        h = self.self_norms[layer_idx](agents)
        h = self.self_attns[layer_idx](h)
        agents = agents + h

        # FFN
        h = self.ffn_norms[layer_idx](agents)
        h = self.ffns[layer_idx](h)
        agents = agents + h

        return agents

    def forward(
        self,
        shape_tokens: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Fuse per-view shape tokens into global shape tokens.

        Args:
            shape_tokens: (B, V, N, D) per-view shape tokens
            view_mask: (B, V) optional mask for valid views

        Returns:
            (B, num_output_tokens, D) global shape tokens
        """
        B, V, N, D = shape_tokens.shape

        # Flatten view dimension
        view_tokens = shape_tokens.reshape(B, V * N, D)

        # Initialize agent tokens
        agents = self.agent_tokens.expand(B, -1, -1)

        # Process through fusion layers
        for i in range(self.num_layers):
            if self.use_checkpoint:
                agents = torch.utils.checkpoint.checkpoint(
                    self._forward_layer, agents, view_tokens, i,
                    use_reentrant=False,
                )
            else:
                agents = self._forward_layer(agents, view_tokens, i)

        # Upsample to output tokens
        output = self.output_tokens.expand(B, -1, -1)
        h = self.upsample_norm(output)
        h = self.upsample_attn(h, context=agents)
        output = output + h

        # Final FFN
        h = self.output_norm(output)
        h = self.output_ffn(h)
        output = output + h

        return output

    def get_agent_tokens(
        self,
        shape_tokens: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get compressed agent token representation.

        Args:
            shape_tokens: (B, V, N, D) per-view shape tokens
            view_mask: (B, V) optional mask for valid views

        Returns:
            (B, num_agent_tokens, D) compressed agent tokens
        """
        B, V, N, D = shape_tokens.shape
        view_tokens = shape_tokens.reshape(B, V * N, D)
        agents = self.agent_tokens.expand(B, -1, -1)

        for i in range(self.num_layers):
            agents = self._forward_layer(agents, view_tokens, i)

        return agents


class CrossViewLayoutFusion(nn.Module):
    """
    Fuses per-view layout (pose) predictions using confidence weighting.

    Each view produces a pose prediction along with a confidence score.
    The final pose is computed as a weighted average on SO(3) for rotation
    and standard weighted average for translation/scale.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
    ):
        """
        Initialize CrossViewLayoutFusion.

        Args:
            channels: Hidden dimension
            num_heads: Number of attention heads for view interaction
            mlp_ratio: MLP expansion ratio
        """
        super().__init__()

        self.channels = channels

        # Cross-view attention for context sharing
        self.cross_view_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.cross_view_attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
        )

        # Confidence prediction
        self.confidence_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.confidence_head = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(channels // 2, 1),
        )

        # Output refinement
        self.output_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.output_ffn = FeedForwardNet(channels, mlp_ratio=mlp_ratio)

    def forward(
        self,
        layout_tokens: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fuse per-view layout tokens into global layout.

        Args:
            layout_tokens: (B, V, D) per-view layout features
            view_mask: (B, V) optional mask for valid views

        Returns:
            Tuple of:
                - global_layout: (B, D) fused global layout features
                - confidence: (B, V) per-view confidence weights
        """
        B, V, D = layout_tokens.shape

        # Cross-view attention for context
        h = self.cross_view_norm(layout_tokens)
        h, _ = self.cross_view_attn(
            h, h, h,
            key_padding_mask=~view_mask if view_mask is not None else None,
        )
        layout_tokens = layout_tokens + h

        # Predict confidence for each view
        h = self.confidence_norm(layout_tokens)
        confidence_logits = self.confidence_head(h).squeeze(-1)  # (B, V)

        # Apply view mask if provided, but check for edge case where all views are masked
        if view_mask is not None:
            # Check if any view is valid per batch item
            has_valid_views = view_mask.any(dim=-1, keepdim=True)  # (B, 1)
            # Only mask if there are valid views, otherwise keep uniform
            confidence_logits = torch.where(
                has_valid_views.expand_as(confidence_logits),
                confidence_logits.masked_fill(~view_mask, float("-inf")),
                confidence_logits  # Keep original if no valid views (will be uniform after softmax)
            )

        # Normalize to get confidence weights
        # Add small epsilon to prevent NaN from softmax of all -inf
        confidence = torch.softmax(confidence_logits, dim=-1)  # (B, V)

        # Handle edge case: if all weights are NaN (all views masked), use uniform weights
        nan_mask = torch.isnan(confidence).any(dim=-1, keepdim=True)
        if nan_mask.any():
            uniform_weights = torch.ones_like(confidence) / confidence.shape[-1]
            confidence = torch.where(nan_mask, uniform_weights, confidence)

        # Weighted sum of layout features
        global_layout = torch.einsum("bv,bvd->bd", confidence, layout_tokens)

        # Output refinement
        h = self.output_norm(global_layout)
        h = self.output_ffn(h)
        global_layout = global_layout + h

        return global_layout, confidence


class CrossViewFusion(nn.Module):
    """
    Combined cross-view fusion for both shape and layout modalities.

    Processes shape tokens through agent-based fusion and layout tokens
    through confidence-weighted fusion.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_agent_tokens: int = 64,
        num_output_tokens: int = 4096,
        num_layers: int = 2,
        mlp_ratio: float = 4.0,
        qk_rms_norm: bool = True,
        qkv_bias: bool = True,
        use_checkpoint: bool = False,
    ):
        """
        Initialize CrossViewFusion.

        Args:
            channels: Hidden dimension
            num_heads: Number of attention heads
            num_agent_tokens: Number of agent tokens for shape fusion
            num_output_tokens: Number of output shape tokens
            num_layers: Number of fusion layers
            mlp_ratio: MLP expansion ratio
            qk_rms_norm: Whether to apply RMS norm
            qkv_bias: Whether to use bias in projections
            use_checkpoint: Whether to use gradient checkpointing
        """
        super().__init__()

        # Shape fusion
        self.shape_fusion = CrossViewShapeFusion(
            channels=channels,
            num_heads=num_heads,
            num_agent_tokens=num_agent_tokens,
            num_output_tokens=num_output_tokens,
            num_layers=num_layers,
            mlp_ratio=mlp_ratio,
            qk_rms_norm=qk_rms_norm,
            qkv_bias=qkv_bias,
            use_checkpoint=use_checkpoint,
        )

        # Layout fusion
        self.layout_fusion = CrossViewLayoutFusion(
            channels=channels,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )

    def forward(
        self,
        shape_tokens: torch.Tensor,
        layout_tokens: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Fuse per-view tokens into global representations.

        Args:
            shape_tokens: (B, V, N, D) per-view shape tokens
            layout_tokens: (B, V, D) per-view layout tokens
            view_mask: (B, V) optional mask for valid views

        Returns:
            Dictionary with:
                - global_shape: (B, num_output_tokens, D) global shape tokens
                - global_layout: (B, D) global layout features
                - layout_confidence: (B, V) per-view layout confidence
        """
        global_shape = self.shape_fusion(shape_tokens, view_mask)
        global_layout, layout_confidence = self.layout_fusion(layout_tokens, view_mask)

        return {
            "global_shape": global_shape,
            "global_layout": global_layout,
            "layout_confidence": layout_confidence,
        }

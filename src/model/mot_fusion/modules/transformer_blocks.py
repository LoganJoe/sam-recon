"""
Transformer blocks for multi-view fusion.

Extends MOTModulatedTransformerCrossBlock from sam3d_objects with
camera conditioning for multi-view processing.
"""

from functools import partial
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils import _pytree

from .attention import MultiHeadAttention
from .blocks import FeedForwardNet
from ...common.norm import LayerNorm32
from .attention import FusionMOTMultiHeadSelfAttention


class MOTFusionTransformerBlock(nn.Module):
    """
    MoT Transformer block for multi-view fusion with camera conditioning.

    Architecture:
    1. Multi-modal self-attention (shape ↔ layout with stop-grad)
    2. Cross-attention to camera features (conditioning)
    3. Separate FFN per modality

    This block processes per-view tokens, with camera pose providing
    geometric context through cross-attention.
    """

    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        latent_names: List[str],
        protect_modality_list: List[str] = None,
        mlp_ratio: float = 4.0,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = True,
        qk_rms_norm_cross: bool = True,
        qkv_bias: bool = True,
        share_mod: bool = False,
    ):
        """
        Initialize MOTFusionTransformerBlock.

        Args:
            channels: Hidden dimension
            ctx_channels: Context dimension for cross-attention (camera features)
            num_heads: Number of attention heads
            latent_names: Names of modalities (e.g., ["shape", "layout"])
            protect_modality_list: Modalities protected from cross-gradients
            mlp_ratio: MLP expansion ratio
            use_checkpoint: Whether to use gradient checkpointing
            use_rope: Whether to use rotary position embedding
            qk_rms_norm: Whether to apply RMS norm to Q and K in self-attention
            qk_rms_norm_cross: Whether to apply RMS norm in cross-attention
            qkv_bias: Whether to use bias in QKV projections
            share_mod: Whether to share modulation parameters
        """
        super().__init__()

        if protect_modality_list is None:
            protect_modality_list = ["shape"]

        self.channels = channels
        self.num_heads = num_heads
        self.latent_names = latent_names
        self.protect_modality_list = protect_modality_list
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod

        # Layer norms (per modality)
        self.norm1 = nn.ModuleDict({
            name: LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
            for name in latent_names
        })
        self.norm2 = nn.ModuleDict({
            name: LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            for name in latent_names
        })
        self.norm3 = nn.ModuleDict({
            name: LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
            for name in latent_names
        })

        # Multi-modal self-attention
        self.self_attn = FusionMOTMultiHeadSelfAttention(
            channels=channels,
            num_heads=num_heads,
            latent_names=latent_names,
            protect_modality_list=protect_modality_list,
            qk_rms_norm=qk_rms_norm,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
        )

        # Cross-attention to camera features (per modality)
        self.cross_attn = nn.ModuleDict({
            name: MultiHeadAttention(
                channels=channels,
                ctx_channels=ctx_channels,
                num_heads=num_heads,
                type="cross",
                attn_mode="full",
                qkv_bias=qkv_bias,
                qk_rms_norm=qk_rms_norm_cross,
            )
            for name in latent_names
        })

        # FFN (per modality, MoT style)
        self.mlp = nn.ModuleDict({
            name: FeedForwardNet(channels, mlp_ratio=mlp_ratio)
            for name in latent_names
        })

        # Adaptive layer norm modulation
        if not share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(channels, 6 * channels, bias=True),
            )
            # Initialize adaLN output to zeros for stable training start
            # This makes scale=0, shift=0, gate=0 initially (identity-like behavior)
            nn.init.zeros_(self.adaLN_modulation[-1].weight)
            nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def _apply_module(self, h: torch.Tensor, module: nn.Module) -> torch.Tensor:
        return module(h)

    def _apply_cross_attn(
        self,
        h: torch.Tensor,
        cross_attn: nn.Module,
        context: torch.Tensor,
    ) -> torch.Tensor:
        return cross_attn(h, context)

    def _apply_modulation(
        self,
        h: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        return h * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def _apply_gate(
        self,
        h: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        return h * gate.unsqueeze(1)

    def _apply_add(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return x + h

    def _moduledict_to_dict(self, module: nn.ModuleDict) -> Dict[str, nn.Module]:
        return {key: mod for key, mod in module.items()}

    def _forward(
        self,
        x: Dict[str, torch.Tensor],
        mod: torch.Tensor,
        context: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the block.

        Args:
            x: Dictionary of {modality_name: (B, N, D) tensor}
            mod: (B, D) modulation signal
            context: (B, ctx_len, ctx_channels) camera features

        Returns:
            Dictionary of {modality_name: (B, N, D) tensor}
        """
        # Get modulation parameters
        if self.share_mod:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(mod).chunk(6, dim=1)
            )

        # 1. Multi-modal self-attention with modulation
        h = _pytree.tree_map(
            self._apply_module, x, self._moduledict_to_dict(self.norm1)
        )
        h = _pytree.tree_map(
            partial(self._apply_modulation, scale=scale_msa, shift=shift_msa), h
        )
        h = self.self_attn(h)
        h = _pytree.tree_map(partial(self._apply_gate, gate=gate_msa), h)
        x = _pytree.tree_map(self._apply_add, x, h)

        # 2. Cross-attention to camera features
        h = _pytree.tree_map(
            self._apply_module, x, self._moduledict_to_dict(self.norm2)
        )
        h = _pytree.tree_map(
            partial(self._apply_cross_attn, context=context),
            h,
            self._moduledict_to_dict(self.cross_attn),
        )
        x = _pytree.tree_map(self._apply_add, x, h)

        # 3. FFN with modulation
        h = _pytree.tree_map(
            self._apply_module, x, self._moduledict_to_dict(self.norm3)
        )
        h = _pytree.tree_map(
            partial(self._apply_modulation, scale=scale_mlp, shift=shift_mlp), h
        )
        h = _pytree.tree_map(
            self._apply_module, h, self._moduledict_to_dict(self.mlp)
        )
        h = _pytree.tree_map(partial(self._apply_gate, gate=gate_mlp), h)
        x = _pytree.tree_map(self._apply_add, x, h)

        return x

    def forward(
        self,
        x: Dict[str, torch.Tensor],
        mod: torch.Tensor,
        context: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional checkpointing.

        Args:
            x: Dictionary of {modality_name: (B, N, D) tensor}
            mod: (B, D) modulation signal
            context: (B, ctx_len, ctx_channels) camera features

        Returns:
            Dictionary of {modality_name: (B, N, D) tensor}
        """
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, mod, context, use_reentrant=False
            )
        return self._forward(x, mod, context)


class MOTFusionTransformerBlockNoMod(nn.Module):
    """
    MoT Transformer block without modulation.

    Simpler version that doesn't require a modulation signal.
    Useful for the cross-view fusion stage where we don't need
    timestep-like conditioning.
    """

    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        latent_names: List[str],
        protect_modality_list: List[str] = None,
        mlp_ratio: float = 4.0,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = True,
        qk_rms_norm_cross: bool = True,
        qkv_bias: bool = True,
    ):
        """
        Initialize MOTFusionTransformerBlockNoMod.

        Args:
            channels: Hidden dimension
            ctx_channels: Context dimension for cross-attention
            num_heads: Number of attention heads
            latent_names: Names of modalities
            protect_modality_list: Modalities protected from cross-gradients
            mlp_ratio: MLP expansion ratio
            use_checkpoint: Whether to use gradient checkpointing
            use_rope: Whether to use rotary position embedding
            qk_rms_norm: Whether to apply RMS norm in self-attention
            qk_rms_norm_cross: Whether to apply RMS norm in cross-attention
            qkv_bias: Whether to use bias in projections
        """
        super().__init__()

        if protect_modality_list is None:
            protect_modality_list = ["shape"]

        self.channels = channels
        self.latent_names = latent_names
        self.use_checkpoint = use_checkpoint

        # Layer norms (per modality)
        self.norm1 = nn.ModuleDict({
            name: LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            for name in latent_names
        })
        self.norm2 = nn.ModuleDict({
            name: LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            for name in latent_names
        })
        self.norm3 = nn.ModuleDict({
            name: LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            for name in latent_names
        })

        # Multi-modal self-attention
        self.self_attn = FusionMOTMultiHeadSelfAttention(
            channels=channels,
            num_heads=num_heads,
            latent_names=latent_names,
            protect_modality_list=protect_modality_list,
            qk_rms_norm=qk_rms_norm,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
        )

        # Cross-attention to context (per modality)
        self.cross_attn = nn.ModuleDict({
            name: MultiHeadAttention(
                channels=channels,
                ctx_channels=ctx_channels,
                num_heads=num_heads,
                type="cross",
                attn_mode="full",
                qkv_bias=qkv_bias,
                qk_rms_norm=qk_rms_norm_cross,
            )
            for name in latent_names
        })

        # FFN (per modality)
        self.mlp = nn.ModuleDict({
            name: FeedForwardNet(channels, mlp_ratio=mlp_ratio)
            for name in latent_names
        })

    def _apply_module(self, h: torch.Tensor, module: nn.Module) -> torch.Tensor:
        return module(h)

    def _apply_cross_attn(
        self,
        h: torch.Tensor,
        cross_attn: nn.Module,
        context: torch.Tensor,
    ) -> torch.Tensor:
        return cross_attn(h, context)

    def _apply_add(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return x + h

    def _moduledict_to_dict(self, module: nn.ModuleDict) -> Dict[str, nn.Module]:
        return {key: mod for key, mod in module.items()}

    def _forward(
        self,
        x: Dict[str, torch.Tensor],
        context: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        # 1. Self-attention
        h = _pytree.tree_map(
            self._apply_module, x, self._moduledict_to_dict(self.norm1)
        )
        h = self.self_attn(h)
        x = _pytree.tree_map(self._apply_add, x, h)

        # 2. Cross-attention
        h = _pytree.tree_map(
            self._apply_module, x, self._moduledict_to_dict(self.norm2)
        )
        h = _pytree.tree_map(
            partial(self._apply_cross_attn, context=context),
            h,
            self._moduledict_to_dict(self.cross_attn),
        )
        x = _pytree.tree_map(self._apply_add, x, h)

        # 3. FFN
        h = _pytree.tree_map(
            self._apply_module, x, self._moduledict_to_dict(self.norm3)
        )
        h = _pytree.tree_map(
            self._apply_module, h, self._moduledict_to_dict(self.mlp)
        )
        x = _pytree.tree_map(self._apply_add, x, h)

        return x

    def forward(
        self,
        x: Dict[str, torch.Tensor],
        context: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with optional checkpointing."""
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, context, use_reentrant=False
            )
        return self._forward(x, context)

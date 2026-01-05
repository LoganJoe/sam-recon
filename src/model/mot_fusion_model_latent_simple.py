"""
MoTFusionModelLatentSimple: Simplified Multi-View Late Fusion Model.

A simplified version of MoTFusionModelLatent designed for numerical stability:
- No adaLN modulation (uses MOTFusionTransformerBlockNoMod)
- Attention pooling instead of agent tokens for cross-view fusion
- Designed to train stably in fp32 before transitioning to mixed precision

Key simplifications:
1. Removes timestep-like modulation that can cause gradient instabilities
2. Single cross-attention pooling instead of multi-layer agent token fusion
3. Uniform confidence weights (no learned weighting)
"""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig

from coach_pl.configuration import configurable
from coach_pl.model import MODEL_REGISTRY

from .mot_fusion.latent_mapping.shape_mapping import ShapeLatentMapping
from .mot_fusion.latent_mapping.layout_mapping import LayoutLatentMapping
from .mot_fusion.modules.embedders import CameraEncoder
from .mot_fusion.modules.transformer_blocks import MOTFusionTransformerBlockNoMod
from .mot_fusion.modules.attention_pooling_fusion import AttentionPoolingFusion

from .decoders.shape_decoder import ShapeDecoder
from .decoders.layout_decoder import LayoutDecoder


@MODEL_REGISTRY.register()
class MoTFusionModelLatentSimple(nn.Module):
    """
    Simplified Multi-View Late Fusion Model using Mixture of Transformers (MoT).

    Architecture:
    1. Input Encoding:
       - Shape tokens: (B, V, N, 8) -> (B*V, N', D) via ShapeLatentMapping
       - Layout tokens: (B, V, 13) -> (B*V, 1, D) via LayoutLatentMapping
       - Camera poses: (B, V, 4, 4) -> (B*V, 1, D) via CameraEncoder

    2. Per-View MoT Blocks (NoMod version - no adaLN):
       - Multi-modal self-attention (shape <-> layout with stop-grad)
       - Cross-attention to camera features
       - Separate FFN per modality

    3. Cross-View Fusion (Attention Pooling):
       - Learnable query tokens attend to all view tokens
       - Single cross-attention layer (numerically stable)

    4. Output Decoding:
       - ShapeDecoder: (B, N, D) -> (B, N, 8)
       - LayoutDecoder: (B, D) -> rotation (6D), translation (3), scale (3)
    """

    @configurable
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_blocks: int,
        mlp_ratio: float,
        shape_in_channels: int,
        num_shape_tokens: int,
        layout_in_channels: int,
        latent_names: List[str],
        protect_modality_list: List[str],
        # Optional parameters with defaults
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = True,
        qk_rms_norm_cross: bool = True,
        # Shape mapping options
        shape_downsample: int = 1,
        shape_downsample_method: str = "conv3d",
        # Camera encoder options
        camera_encoder_type: str = "fourier",
        camera_frequency_embedding_size: int = 256,
    ):
        """
        Initialize the MoTFusionModelLatentSimple.

        Args:
            d_model: Hidden dimension
            num_heads: Number of attention heads
            num_blocks: Number of transformer blocks
            mlp_ratio: MLP expansion ratio
            shape_in_channels: Shape token channels (8)
            num_shape_tokens: Number of shape tokens (4096)
            layout_in_channels: Layout token channels (13)
            latent_names: Names of modalities for MoT
            protect_modality_list: Modalities protected from cross-gradients
            use_checkpoint: Whether to use gradient checkpointing
            use_rope: Whether to use rotary position embedding
            qk_rms_norm: Whether to apply RMS norm to Q and K
            qk_rms_norm_cross: Whether to apply RMS norm in cross-attention
            shape_downsample: Downsampling factor for shape tokens
            shape_downsample_method: Method for downsampling
            camera_encoder_type: Type of camera encoding
            camera_frequency_embedding_size: Fourier embedding size
        """
        super().__init__()

        # Store config
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.mlp_ratio = mlp_ratio
        self.shape_in_channels = shape_in_channels
        self.num_shape_tokens = num_shape_tokens
        self.layout_in_channels = layout_in_channels
        self.latent_names = latent_names
        self.protect_modality_list = protect_modality_list

        # ============================================
        # Input Encoders
        # ============================================

        # Shape latent mapping: (B, V, N, 8) -> (B*V, N', D)
        self.shape_mapping = ShapeLatentMapping(
            in_channels=shape_in_channels,
            model_channels=d_model,
            num_tokens=num_shape_tokens,
            downsample=shape_downsample,
            downsample_method=shape_downsample_method,
        )

        # Layout latent mapping: (B, V, 12) -> (B*V, D)
        self.layout_mapping = LayoutLatentMapping(
            in_channels=layout_in_channels,
            model_channels=d_model,
        )

        # Camera encoder: (B, V, 4, 4) -> (B, V, D)
        self.camera_encoder = CameraEncoder(
            hidden_size=d_model,
            frequency_embedding_size=camera_frequency_embedding_size,
            encoder_type=camera_encoder_type,
        )

        # ============================================
        # Per-View MoT Transformer Blocks (NoMod)
        # ============================================

        # NOTE: No modulation embedding (removed for stability)
        # Uses MOTFusionTransformerBlockNoMod instead of MOTFusionTransformerBlock

        # MoT blocks without adaLN modulation
        self.blocks = nn.ModuleList([
            MOTFusionTransformerBlockNoMod(
                channels=d_model,
                ctx_channels=d_model,  # Camera features
                num_heads=num_heads,
                latent_names=latent_names,
                protect_modality_list=protect_modality_list,
                mlp_ratio=mlp_ratio,
                use_checkpoint=use_checkpoint,
                use_rope=use_rope,
                qk_rms_norm=qk_rms_norm,
                qk_rms_norm_cross=qk_rms_norm_cross,
                qkv_bias=True,
            )
            for _ in range(num_blocks)
        ])

        # ============================================
        # Cross-View Fusion (Attention Pooling)
        # ============================================

        # Simple attention pooling instead of agent-token fusion
        self.cross_view_fusion = AttentionPoolingFusion(
            channels=d_model,
            num_heads=num_heads,
            num_shape_tokens=num_shape_tokens,
            qk_rms_norm=qk_rms_norm,
            qkv_bias=True,
        )

        # ============================================
        # Output Decoders
        # ============================================

        # Shape decoder: (B, N, D) -> (B, N, 8)
        self.shape_decoder = ShapeDecoder(
            model_channels=d_model,
            out_channels=shape_in_channels,
            num_tokens=num_shape_tokens,
            num_layers=2,
        )

        # Layout decoder: (B, D) -> rotation, translation, scale
        self.layout_decoder = LayoutDecoder(
            model_channels=d_model,
            rotation_repr="6d",
        )

        # Initialize weights
        self._init_weights()

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Dict[str, Any]:
        """Extract parameters from config."""
        model_cfg = getattr(cfg, "MODEL", cfg)
        return {
            "d_model": model_cfg.D_MODEL,
            "num_heads": model_cfg.NUM_HEADS,
            "num_blocks": model_cfg.NUM_BLOCKS,
            "mlp_ratio": model_cfg.MLP_RATIO,
            "shape_in_channels": model_cfg.SHAPE_TOKEN.IN_CHANNELS,
            "num_shape_tokens": model_cfg.SHAPE_TOKEN.NUM_TOKENS,
            "layout_in_channels": model_cfg.LAYOUT_TOKEN.IN_CHANNELS,
            "latent_names": list(model_cfg.LATENT_NAMES),
            "protect_modality_list": list(model_cfg.PROTECT_MODALITY_LIST),
            "use_checkpoint": model_cfg.get("USE_CHECKPOINT", False),
            "use_rope": model_cfg.get("USE_ROPE", False),
            "qk_rms_norm": model_cfg.get("QK_RMS_NORM", True),
            "qk_rms_norm_cross": model_cfg.get("QK_RMS_NORM_CROSS", True),
            "shape_downsample": model_cfg.SHAPE_TOKEN.get("DOWNSAMPLE", 1),
            "shape_downsample_method": model_cfg.SHAPE_TOKEN.get("DOWNSAMPLE_METHOD", "conv3d"),
            "camera_encoder_type": model_cfg.CAMERA_ENCODER.get("TYPE", "fourier"),
            "camera_frequency_embedding_size": model_cfg.CAMERA_ENCODER.get("FREQUENCY_EMBEDDING_SIZE", 256),
        }

    def _init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            batch: Dictionary containing:
                - shape_tokens: (B, V, N, 8) per-view shape tokens
                - layout_tokens: (B, V, 13) per-view layout tokens
                - camera_poses: (B, V, 4, 4) camera-to-world matrices
                - view_mask: (B, V) optional mask for valid views

        Returns:
            Dictionary containing:
                - global_shape: (B, N, 8) fused global shape tokens
                - global_rotation: (B, 6) global rotation (6D repr)
                - global_translation: (B, 3) global translation
                - global_scale: (B, 3) global scale
                - global_trans_scale: (B, 1) global trans_scale
                - layout_confidence: (B, V) per-view confidence weights
        """
        shape_tokens = batch["shape_tokens"]  # (B, V, N, 8)
        rotations = batch["rotations"]      # (B, V, 6)
        translations = batch["translations"]  # (B, V, 3)
        scales = batch["scales"]            # (B, V, 3)
        layout_tokens = torch.cat([rotations, translations, scales], dim=-1)  # (B, V, 12)
        camera_poses = batch["camera_poses"]  # (B, V, 4, 4)
        view_mask = batch.get("view_mask", None)  # (B, V) optional

        B, V, N, C = shape_tokens.shape

        # ============================================
        # 1. Input Encoding
        # ============================================

        shape_h = self.shape_mapping.to_model_dim(shape_tokens)
        shape_h = shape_h.reshape(B * V, -1, self.d_model)
        N_down = shape_h.shape[1]

        layout_h = self.layout_mapping.to_model_dim(layout_tokens)
        layout_h = layout_h.reshape(B * V, self.d_model)
        layout_h = layout_h.unsqueeze(1)

        camera_h = self.camera_encoder(camera_poses)
        camera_h = camera_h.reshape(B * V, 1, self.d_model)

        # ============================================
        # 2. Per-View MoT Processing (NoMod blocks)
        # ============================================

        # Create modality dictionary for MoT attention
        x = {
            "shape": shape_h,  # (B*V, N', D)
            "layout": layout_h,  # (B*V, 1, D)
        }

        # Process through MoT blocks (no modulation signal needed)
        for block in self.blocks:
            x = block(x, context=camera_h)

        # Extract processed tokens
        shape_h = x["shape"]  # (B*V, N', D)
        layout_h = x["layout"].squeeze(1)  # (B*V, D)

        # Reshape for cross-view fusion
        shape_h = shape_h.reshape(B, V, N_down, self.d_model)  # (B, V, N', D)
        layout_h = layout_h.reshape(B, V, self.d_model)  # (B, V, D)

        # ============================================
        # 3. Cross-View Fusion (Attention Pooling)
        # ============================================

        fusion_outputs = self.cross_view_fusion(
            shape_tokens=shape_h,
            layout_tokens=layout_h,
            view_mask=view_mask,
        )

        global_shape_h = fusion_outputs["global_shape"]  # (B, N, D)
        global_layout_h = fusion_outputs["global_layout"]  # (B, D)
        layout_confidence = fusion_outputs["layout_confidence"]  # (B, V)

        # ============================================
        # 4. Output Decoding
        # ============================================

        # Decode global shape: (B, N, D) -> (B, N, 8)
        global_shape = self.shape_decoder(global_shape_h)

        # Decode global layout: (B, D) -> dict of rotation, translation, scale
        layout_outputs = self.layout_decoder(global_layout_h)

        return {
            "global_shape": global_shape,
            "global_rotation": layout_outputs["rotation"],
            "global_translation": layout_outputs["translation"],
            "global_scale": layout_outputs["scale"],
            "layout_confidence": layout_confidence,
        }

    def get_per_view_outputs(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Get per-view predictions (useful for visualization/debugging).

        Similar to forward() but returns per-view shape and layout
        predictions before cross-view fusion.
        """
        shape_tokens = batch["shape_tokens"]
        layout_tokens = batch["layout_tokens"]
        camera_poses = batch["camera_poses"]

        B, V, N, C = shape_tokens.shape

        # Input encoding
        shape_h = self.shape_mapping.to_model_dim(shape_tokens).reshape(B * V, -1, self.d_model)
        layout_h = self.layout_mapping.to_model_dim(layout_tokens).reshape(B * V, self.d_model).unsqueeze(1)
        camera_h = self.camera_encoder(camera_poses).reshape(B * V, 1, self.d_model)

        # MoT processing (no modulation)
        x = {"shape": shape_h, "layout": layout_h}

        for block in self.blocks:
            x = block(x, context=camera_h)

        # Decode per-view outputs
        per_view_shape = self.shape_mapping.to_output_dim(
            x["shape"].reshape(B, V, -1, self.d_model)
        )  # (B, V, N, 8)

        per_view_layout = self.layout_decoder.forward_as_tensor(
            x["layout"].squeeze(1).reshape(B, V, self.d_model)
        )  # (B, V, 13)

        return {
            "per_view_shape": per_view_shape,
            "per_view_layout": per_view_layout,
        }

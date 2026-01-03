"""
MoTFusionModelVoxel: Multi-View Late Fusion with Voxel Output.

Voxel model that additionally decodes shape tokens to voxels using
SparseStructureDecoder, applies predicted transforms, and outputs
transformed voxels for CD/IoU supervision.

Architecture:
- Same MoT backbone as latent model
- Additional SparseStructureDecoder (frozen) for voxel decoding
- Transform application to produce world-space voxels
"""

from typing import Any, Dict, List, Optional
import os

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from coach_pl.configuration import configurable
from coach_pl.model import MODEL_REGISTRY
from src.model.decoders.sparse_structure_vae import SparseStructureDecoder

from .mot_fusion.latent_mapping.shape_mapping import ShapeLatentMapping
from .mot_fusion.latent_mapping.layout_mapping import LayoutLatentMapping
from .mot_fusion.modules.embedders import CameraEncoder, ViewPositionalEmbedding
from .mot_fusion.modules.transformer_blocks import MOTFusionTransformerBlock
from .mot_fusion.modules.cross_view_fusion import CrossViewFusion
from .mot_fusion.utils.voxel_transform import apply_rts_to_voxel_grid

from .decoders.shape_decoder import ShapeDecoder
from .decoders.layout_decoder import LayoutDecoder


@MODEL_REGISTRY.register()
class MoTFusionModelVoxel(nn.Module):
    """
    Multi-View Late Fusion Model with Voxel Output.

    Same backbone as latent model, but additionally:
    - Decodes shape tokens to voxel grid using SparseStructureDecoder
    - Applies predicted transforms (R, T, S) to voxel
    - Outputs transformed voxel for CD/IoU supervision

    Architecture:
    1. Input Encoding (same as latent model)
    2. Per-View MoT Blocks (same as latent model)
    3. Cross-View Fusion (same as latent model)
    4. Output Decoding:
       - Shape tokens -> SparseStructureDecoder -> Voxel grid
       - Apply R, T, S transforms -> Transformed voxel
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
        # Optional backbone parameters
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = True,
        qk_rms_norm_cross: bool = True,
        share_mod: bool = False,
        # Shape mapping options
        shape_downsample: int = 1,
        shape_downsample_method: str = "conv3d",
        shape_upsample_method: str = "conv3d_transpose",
        # Camera encoder options
        camera_encoder_type: str = "fourier",
        camera_frequency_embedding_size: int = 256,
        # Cross-view fusion options
        num_agent_tokens: int = 64,
        num_fusion_layers: int = 2,
        # Voxel-specific parameters
        ss_decoder_out_channels: int = 1,
        ss_decoder_latent_channels: int = 8,
        ss_decoder_num_res_blocks: int = 2,
        ss_decoder_num_res_blocks_middle: int = 2,
        ss_decoder_channels: List[int] = [512, 128, 32],
        ss_decoder_reshape_input_to_cube: bool = False,
        ss_decoder_ckpt_path: Optional[str] = None,
        voxel_resolution: int = 64,
        freeze_ss_decoder: bool = True,
    ):
        """
        Initialize the MoTFusionModelVoxel.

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
            share_mod: Whether to share modulation parameters
            shape_downsample: Downsampling factor for shape tokens
            shape_downsample_method: Method for downsampling
            shape_upsample_method: Method for upsampling
            camera_encoder_type: Type of camera encoding
            camera_frequency_embedding_size: Fourier embedding size
            num_agent_tokens: Number of agent tokens for fusion
            num_fusion_layers: Number of cross-view fusion layers
            ss_decoder_config_path: Path to SparseStructureDecoder config
            ss_decoder_ckpt_path: Path to SparseStructureDecoder checkpoint
            voxel_resolution: Output voxel grid resolution
            freeze_ss_decoder: Whether to freeze the SS decoder weights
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
        self.voxel_resolution = voxel_resolution
        self.freeze_ss_decoder = freeze_ss_decoder

        # ============================================
        # Input Encoders (same as latent model)
        # ============================================

        # Shape latent mapping: (B, V, N, 8) -> (B*V, N', D)
        self.shape_mapping = ShapeLatentMapping(
            in_channels=shape_in_channels,
            model_channels=d_model,
            num_tokens=num_shape_tokens,
            downsample=shape_downsample,
            downsample_method=shape_downsample_method,
            upsample_method=shape_upsample_method,
        )

        # Layout latent mapping: (B, V, 13) -> (B*V, D)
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

        # View positional embedding
        self.view_pos_emb = ViewPositionalEmbedding(
            hidden_size=d_model,
            max_views=16,
        )

        # ============================================
        # Per-View MoT Transformer Blocks
        # ============================================

        # Learnable modulation embedding
        self.mod_emb = nn.Parameter(torch.randn(1, d_model) * 0.02)

        # MoT blocks
        self.blocks = nn.ModuleList([
            MOTFusionTransformerBlock(
                channels=d_model,
                ctx_channels=d_model,
                num_heads=num_heads,
                latent_names=latent_names,
                protect_modality_list=protect_modality_list,
                mlp_ratio=mlp_ratio,
                use_checkpoint=use_checkpoint,
                use_rope=use_rope,
                qk_rms_norm=qk_rms_norm,
                qk_rms_norm_cross=qk_rms_norm_cross,
                qkv_bias=True,
                share_mod=share_mod,
            )
            for _ in range(num_blocks)
        ])

        # ============================================
        # Cross-View Fusion
        # ============================================

        self.cross_view_fusion = CrossViewFusion(
            channels=d_model,
            num_heads=num_heads,
            num_agent_tokens=num_agent_tokens,
            num_output_tokens=num_shape_tokens,
            num_layers=num_fusion_layers,
            mlp_ratio=mlp_ratio,
            qk_rms_norm=qk_rms_norm,
            qkv_bias=True,
            use_checkpoint=use_checkpoint,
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
            predict_trans_scale=True,
        )

        # ============================================
        # SparseStructureDecoder for Voxel Output
        # ============================================

        self.ss_decoder = self._load_ss_decoder(
            ss_decoder_out_channels,
            ss_decoder_latent_channels,
            ss_decoder_num_res_blocks,
            ss_decoder_num_res_blocks_middle,
            ss_decoder_channels,
            ss_decoder_reshape_input_to_cube,
            ss_decoder_ckpt_path,
        )
        if freeze_ss_decoder and self.ss_decoder is not None:
            for p in self.ss_decoder.parameters():
                p.requires_grad = False
            self.ss_decoder.eval()

        # Initialize weights
        self._init_weights()

    def _load_ss_decoder(
        self,
        out_channels: int = 1,
        latent_channels: int = 8,
        num_res_blocks: int = 2,
        num_res_blocks_middle: int = 2,
        channels: List[int] = [512, 128, 32],
        reshape_input_to_cube: bool = False,
        ckpt_path: Optional[str] = None,
    ) -> nn.Module:
        decoder = SparseStructureDecoder(
            out_channels=out_channels,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            num_res_blocks_middle=num_res_blocks_middle,
            channels=channels,
            reshape_input_to_cube=reshape_input_to_cube,
        )

        # Load weights if checkpoint provided
        if ckpt_path is not None and os.path.exists(ckpt_path):
            file_ext = os.path.splitext(ckpt_path)[1]
            if file_ext == ".safetensors":
                from safetensors.torch import load_file
                state_dict = load_file(ckpt_path)
            else:
                state_dict = torch.load(ckpt_path, weights_only=True)
            decoder.load_state_dict(state_dict)

        return decoder

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Dict[str, Any]:
        """Extract parameters from config."""
        model_cfg = getattr(cfg, "MODEL", cfg)

        # Get SS decoder config
        ss_decoder_cfg = model_cfg.get("SS_DECODER", {})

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
            "share_mod": model_cfg.get("SHARE_MOD", False),
            "shape_downsample": model_cfg.SHAPE_TOKEN.get("DOWNSAMPLE", 1),
            "shape_downsample_method": model_cfg.SHAPE_TOKEN.get("DOWNSAMPLE_METHOD", "conv3d"),
            "shape_upsample_method": model_cfg.SHAPE_TOKEN.get("UPSAMPLE_METHOD", "conv3d_transpose"),
            "camera_encoder_type": model_cfg.CAMERA_ENCODER.get("TYPE", "fourier"),
            "camera_frequency_embedding_size": model_cfg.CAMERA_ENCODER.get("FREQUENCY_EMBEDDING_SIZE", 256),
            "num_agent_tokens": model_cfg.CROSS_VIEW_FUSION.get("NUM_AGENT_TOKENS", 64),
            "num_fusion_layers": model_cfg.CROSS_VIEW_FUSION.get("NUM_LAYERS", 2),
            # Voxel-specific
            "ss_decoder_out_channels": ss_decoder_cfg.get("OUT_CHANNELS", 1),
            "ss_decoder_latent_channels": ss_decoder_cfg.get("LATENT_CHANNELS", 8),
            "ss_decoder_num_res_blocks": ss_decoder_cfg.get("NUM_RES_BLOCKS", 2),
            "ss_decoder_num_res_blocks_middle": ss_decoder_cfg.get("NUM_RES_BLOCKS_MIDDLE", 2),
            "ss_decoder_channels": ss_decoder_cfg.get("CHANNELS", [512, 128, 32]),
            "ss_decoder_reshape_input_to_cube": ss_decoder_cfg.get("RESHAPE_INPUT_TO_CUBE", False),
            "ss_decoder_ckpt_path": ss_decoder_cfg.get("CKPT_PATH", None),
            "voxel_resolution": model_cfg.get("VOXEL_RESOLUTION", 64),
            "freeze_ss_decoder": ss_decoder_cfg.get("FREEZE", True),
        }

    def _init_weights(self):
        """Initialize model weights (excluding SS decoder)."""
        for name, m in self.named_modules():
            # Skip SS decoder weights
            if "ss_decoder" in name:
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _decode_to_voxel(self, shape_tokens: torch.Tensor) -> torch.Tensor:
        """
        Decode shape tokens to voxel grid using SparseStructureDecoder.

        Args:
            shape_tokens: (B, N, 8) shape tokens where N=4096 (16^3)

        Returns:
            (B, 1, 64, 64, 64) voxel occupancy grid
        """
        if self.ss_decoder is None:
            raise RuntimeError(
                "SparseStructureDecoder not initialized. "
                "Provide ss_decoder_config_path in config."
            )

        B = shape_tokens.shape[0]

        # Reshape: (B, 4096, 8) -> (B, 8, 4096) -> (B, 8, 16, 16, 16)
        x = shape_tokens.permute(0, 2, 1).contiguous()
        x = x.view(B, self.shape_in_channels, 16, 16, 16)

        # Decode to voxel grid
        # During training with frozen decoder, use no_grad
        if self.freeze_ss_decoder and not self.training:
            with torch.no_grad():
                voxel = self.ss_decoder(x)
        else:
            voxel = self.ss_decoder(x)

        return voxel

    def _apply_transform_to_voxel(
        self,
        voxel: torch.Tensor,
        rotation_6d: torch.Tensor,
        translation: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply rotation, translation, scale transforms to voxel grid.

        Args:
            voxel: (B, 1, R, R, R) voxel grid in canonical space
            rotation_6d: (B, 6) 6D rotation representation
            translation: (B, 3) translation vector
            scale: (B, 3) scale factors

        Returns:
            (B, 1, R, R, R) transformed voxel grid in world space
        """
        return apply_rts_to_voxel_grid(
            voxel,
            rotation_6d,
            translation,
            scale,
            output_resolution=self.voxel_resolution,
        )

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Forward pass with voxel output.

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
                - pred_voxel: (B, 1, 64, 64, 64) decoded voxel (canonical)
                - pred_voxel_transformed: (B, 1, 64, 64, 64) transformed voxel
        """
        shape_tokens = batch["shape_tokens"]  # (B, V, N, 8)
        layout_tokens = batch["layout_tokens"]  # (B, V, 13)
        camera_poses = batch["camera_poses"]  # (B, V, 4, 4)
        view_mask = batch.get("view_mask", None)

        B, V, N, C = shape_tokens.shape

        # ============================================
        # 1. Input Encoding
        # ============================================

        shape_h = self.shape_mapping.to_model_dim(shape_tokens)
        shape_h = shape_h.reshape(B * V, -1, self.d_model)
        N_down = shape_h.shape[1]

        layout_h = self.layout_mapping.to_model_dim(layout_tokens)
        layout_h = layout_h.reshape(B * V, self.d_model).unsqueeze(1)

        camera_h = self.camera_encoder(camera_poses)
        camera_h = camera_h.reshape(B * V, 1, self.d_model)

        # ============================================
        # 2. Per-View MoT Processing
        # ============================================

        x = {
            "shape": shape_h,
            "layout": layout_h,
        }
        mod = self.mod_emb.expand(B * V, -1)

        for block in self.blocks:
            x = block(x, mod, context=camera_h)

        shape_h = x["shape"]
        layout_h = x["layout"].squeeze(1)

        shape_h = shape_h.reshape(B, V, N_down, self.d_model)
        layout_h = layout_h.reshape(B, V, self.d_model)

        # ============================================
        # 3. Cross-View Fusion
        # ============================================

        fusion_outputs = self.cross_view_fusion(
            shape_tokens=shape_h,
            layout_tokens=layout_h,
            view_mask=view_mask,
        )

        global_shape_h = fusion_outputs["global_shape"]
        global_layout_h = fusion_outputs["global_layout"]
        layout_confidence = fusion_outputs["layout_confidence"]

        # ============================================
        # 4. Output Decoding (Latent)
        # ============================================

        global_shape = self.shape_decoder(global_shape_h)
        layout_outputs = self.layout_decoder(global_layout_h)

        global_rotation = layout_outputs["rotation"]
        global_translation = layout_outputs["translation"]
        global_scale = layout_outputs["scale"]
        global_trans_scale = layout_outputs.get("trans_scale", None)

        # ============================================
        # 5. Voxel Decoding and Transform
        # ============================================

        # Decode shape tokens to voxel
        pred_voxel = self._decode_to_voxel(global_shape)

        # Apply transforms to get world-space voxel
        pred_voxel_transformed = self._apply_transform_to_voxel(
            pred_voxel,
            global_rotation,
            global_translation,
            global_scale,
        )

        return {
            "global_shape": global_shape,
            "global_rotation": global_rotation,
            "global_translation": global_translation,
            "global_scale": global_scale,
            "global_trans_scale": global_trans_scale,
            "layout_confidence": layout_confidence,
            "pred_voxel": pred_voxel,
            "pred_voxel_transformed": pred_voxel_transformed,
        }

    def forward_latent_only(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Forward pass without voxel decoding (for efficiency during some stages).

        Returns same outputs as MoTFusionModelLatent.
        """
        shape_tokens = batch["shape_tokens"]
        layout_tokens = batch["layout_tokens"]
        camera_poses = batch["camera_poses"]
        view_mask = batch.get("view_mask", None)

        B, V, N, C = shape_tokens.shape

        # Input encoding
        shape_h = self.shape_mapping.to_model_dim(shape_tokens)
        shape_h = shape_h.reshape(B * V, -1, self.d_model)
        N_down = shape_h.shape[1]

        layout_h = self.layout_mapping.to_model_dim(layout_tokens)
        layout_h = layout_h.reshape(B * V, self.d_model).unsqueeze(1)

        camera_h = self.camera_encoder(camera_poses)
        camera_h = camera_h.reshape(B * V, 1, self.d_model)

        # MoT processing
        x = {"shape": shape_h, "layout": layout_h}
        mod = self.mod_emb.expand(B * V, -1)

        for block in self.blocks:
            x = block(x, mod, context=camera_h)

        shape_h = x["shape"].reshape(B, V, N_down, self.d_model)
        layout_h = x["layout"].squeeze(1).reshape(B, V, self.d_model)

        # Cross-view fusion
        fusion_outputs = self.cross_view_fusion(
            shape_tokens=shape_h,
            layout_tokens=layout_h,
            view_mask=view_mask,
        )

        # Decode
        global_shape = self.shape_decoder(fusion_outputs["global_shape"])
        layout_outputs = self.layout_decoder(fusion_outputs["global_layout"])

        return {
            "global_shape": global_shape,
            "global_rotation": layout_outputs["rotation"],
            "global_translation": layout_outputs["translation"],
            "global_scale": layout_outputs["scale"],
            "global_trans_scale": layout_outputs.get("trans_scale", None),
            "layout_confidence": fusion_outputs["layout_confidence"],
        }

    def train(self, mode: bool = True):
        """
        Set training mode, keeping SS decoder in eval mode if frozen.
        """
        super().train(mode)
        if self.freeze_ss_decoder and self.ss_decoder is not None:
            self.ss_decoder.eval()
        return self

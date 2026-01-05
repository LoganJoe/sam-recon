"""
SparseStructureVAEFinetune: Model for finetuning sparse structure VAE.

Architecture: Input voxel -> Encoder (trainable) -> Latent Adapter -> Decoder (frozen) -> Reconstructed voxel

The decoder is frozen and loaded from a pretrained checkpoint.
Only the encoder (and optionally a latent adapter) is trained to learn a latent
representation that can be decoded by the frozen decoder.

Key training techniques:
1. Latent adapter: Per-channel affine transform z' = a * z + b to fix scale/shift mismatch
2. Gradient flow: Decoder is frozen but NOT detached - gradients flow through to encoder
3. Beta warmup: KL weight starts at 0 and ramps up to prevent posterior collapse
4. Cycle consistency: E(D(z_prior)) ≈ z_prior to keep latents on the decoder's manifold
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import os

import torch
import torch.nn as nn
from omegaconf import DictConfig
from safetensors.torch import load_file
from loguru import logger

from coach_pl.configuration import configurable
from coach_pl.model import MODEL_REGISTRY

from .decoders.sparse_structure_vae import (
    SparseStructureEncoder,
    SparseStructureDecoder,
)


class LatentAdapter(nn.Module):
    """
    Per-channel affine adapter for latent space alignment.

    Learns z' = scale * z + bias to fix scale/shift mismatch between
    encoder output and decoder expected input.

    Initialized near identity (scale=1, bias=0) with small perturbation.
    """

    def __init__(self, latent_channels: int, init_scale: float = 1.0):
        super().__init__()
        self.latent_channels = latent_channels

        # Initialize scale near 1 and bias near 0
        self.scale = nn.Parameter(torch.ones(1, latent_channels, 1, 1, 1) * init_scale)
        self.bias = nn.Parameter(torch.zeros(1, latent_channels, 1, 1, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Apply per-channel affine transform."""
        return self.scale * z + self.bias

    def regularization_loss(self) -> torch.Tensor:
        """
        Regularization to keep adapter near identity.
        Loss = ||scale - 1||^2 + ||bias||^2
        """
        scale_reg = (self.scale - 1.0).pow(2).mean()
        bias_reg = self.bias.pow(2).mean()
        return scale_reg + bias_reg


@MODEL_REGISTRY.register()
class SparseStructureVAEFinetune(nn.Module):
    """
    Sparse Structure VAE model for finetuning.

    This model consists of:
    - Encoder: Maps input voxel to latent distribution (trainable)
    - Decoder: Maps latent to reconstructed voxel (frozen)

    The decoder is loaded from a pretrained checkpoint and frozen.
    Training optimizes the encoder to produce latent codes that
    the frozen decoder can decode back to the input.

    Args:
        cfg: Configuration object containing model settings
    """

    @configurable
    def __init__(
        self,
        # Encoder params
        enc_in_channels: int = 1,
        enc_latent_channels: int = 8,
        enc_num_res_blocks: int = 2,
        enc_num_res_blocks_middle: int = 2,
        enc_channels: List[int] = [32, 128, 512],
        enc_norm_type: str = "layer",
        enc_use_fp16: bool = False,
        enc_ckpt_path: Optional[str] = None,
        # Decoder params
        dec_out_channels: int = 1,
        dec_latent_channels: int = 8,
        dec_num_res_blocks: int = 2,
        dec_num_res_blocks_middle: int = 2,
        dec_channels: List[int] = [512, 128, 32],
        dec_norm_type: str = "layer",
        dec_reshape_input_to_cube: bool = False,
        dec_use_fp16: bool = False,
        dec_ckpt_path: Optional[str] = None,
        freeze_decoder: bool = True,
    ):
        """
        Initialize the model.

        Args:
            enc_*: Encoder configuration
            dec_*: Decoder configuration
            freeze_decoder: Whether to freeze decoder weights
            use_latent_adapter: Whether to use per-channel affine adapter
            adapter_init_scale: Initial scale for adapter (default 1.0 = identity)
        """
        super().__init__()

        self.freeze_decoder = freeze_decoder
        self.latent_channels = enc_latent_channels

        # Build encoder
        self.encoder = SparseStructureEncoder(
            in_channels=enc_in_channels,
            latent_channels=enc_latent_channels,
            num_res_blocks=enc_num_res_blocks,
            num_res_blocks_middle=enc_num_res_blocks_middle,
            channels=enc_channels,
            norm_type=enc_norm_type,
            use_fp16=enc_use_fp16,
        )

        # Load encoder checkpoint if provided
        if enc_ckpt_path is not None and os.path.exists(enc_ckpt_path):
            self._load_encoder_weights(enc_ckpt_path)

        # Build decoder
        self.decoder = SparseStructureDecoder(
            out_channels=dec_out_channels,
            latent_channels=dec_latent_channels,
            num_res_blocks=dec_num_res_blocks,
            num_res_blocks_middle=dec_num_res_blocks_middle,
            channels=dec_channels,
            norm_type=dec_norm_type,
            reshape_input_to_cube=dec_reshape_input_to_cube,
            use_fp16=dec_use_fp16,
        )

        # Load decoder checkpoint
        if dec_ckpt_path is not None:
            self._load_decoder_weights(dec_ckpt_path)

        # Freeze decoder if specified
        if freeze_decoder:
            self._freeze_decoder()

    def _load_encoder_weights(self, ckpt_path: str) -> None:
        """Load pretrained encoder weights."""
        logger.info(f"Loading encoder weights from {ckpt_path}")

        if ckpt_path.endswith(".safetensors"):
            state_dict = load_file(ckpt_path)
        else:
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            if "model" in state_dict:
                state_dict = state_dict["model"]

        # Filter encoder keys
        encoder_state = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                encoder_state[k.replace("encoder.", "")] = v
            elif not k.startswith("decoder."):
                # Might be direct encoder weights
                encoder_state[k] = v

        if encoder_state:
            missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
            if missing:
                logger.warning(f"Missing encoder keys: {missing}")
            if unexpected:
                logger.warning(f"Unexpected encoder keys: {unexpected}")
            logger.info(f"Loaded {len(encoder_state)} encoder parameters")

    def _load_decoder_weights(self, ckpt_path: str) -> None:
        """Load pretrained decoder weights."""
        if not os.path.exists(ckpt_path):
            logger.warning(f"Decoder checkpoint not found: {ckpt_path}")
            return

        logger.info(f"Loading decoder weights from {ckpt_path}")

        if ckpt_path.endswith(".safetensors"):
            state_dict = load_file(ckpt_path)
        else:
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            if "model" in state_dict:
                state_dict = state_dict["model"]

        # Filter decoder keys
        decoder_state = {}
        for k, v in state_dict.items():
            if k.startswith("decoder."):
                decoder_state[k.replace("decoder.", "")] = v
            elif not k.startswith("encoder."):
                # Might be direct decoder weights
                decoder_state[k] = v

        if decoder_state:
            missing, unexpected = self.decoder.load_state_dict(decoder_state, strict=False)
            if missing:
                logger.warning(f"Missing decoder keys: {missing}")
            if unexpected:
                logger.warning(f"Unexpected decoder keys: {unexpected}")
            logger.info(f"Loaded {len(decoder_state)} decoder parameters")
        else:
            logger.warning("No decoder weights found in checkpoint")

    def _freeze_decoder(self) -> None:
        """Freeze decoder parameters."""
        logger.info("Freezing decoder parameters")
        for param in self.decoder.parameters():
            param.requires_grad = False
        self.decoder.eval()

    def train(self, mode: bool = True):
        """Set training mode, keeping decoder in eval mode if frozen."""
        super().train(mode)
        if self.freeze_decoder:
            self.decoder.eval()
        return self

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        IMPORTANT: Decoder is frozen but NOT detached. Gradients flow through
        the decoder to update the encoder. This is critical for training!

        Args:
            batch: Dictionary containing:
                - ss: (B, 1, R, R, R) input voxel grid

        Returns:
            Dictionary containing:
                - logits: (B, 1, R, R, R) reconstruction logits
                - recon: (B, 1, R, R, R) reconstruction (sigmoid of logits)
                - z: (B, C, D, H, W) latent code (after adapter if used)
                - z_raw: (B, C, D, H, W) raw latent code (before adapter)
                - mean: (B, C, D, H, W) latent mean
                - logvar: (B, C, D, H, W) latent log variance
        """
        ss = batch["ss"]  # (B, 1, R, R, R)

        # Encode
        z, mean, logvar = self.encoder(ss, sample_posterior=True, return_raw=True)


        # Decode - NO torch.no_grad()! Gradients must flow through decoder to encoder
        # The decoder parameters are frozen (requires_grad=False) but the computation
        # graph is preserved for gradient flow to the encoder
        logits = self.decoder(z)


        return {
            "logits": logits,
            "z": z,
            "mean": mean,
            "logvar": logvar,
        }

    def encode(
        self,
        ss: torch.Tensor,
        sample_posterior: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Encode input voxel to latent code.

        Args:
            ss: (B, 1, R, R, R) input voxel grid
            sample_posterior: Whether to sample from posterior

        Returns:
            Latent code z, or (z, mean, logvar) if return_raw=True
        """
        return self.encoder(ss, sample_posterior=sample_posterior, return_raw=True)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent code to voxel.

        Args:
            z: (B, C, D, H, W) latent code

        Returns:
            (B, 1, R, R, R) reconstruction logits
        """
        if self.freeze_decoder:
            with torch.no_grad():
                return self.decoder(z)
        return self.decoder(z)

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Dict[str, Any]:
        """Build model parameters from config."""
        enc_cfg = cfg.MODEL.ENCODER
        dec_cfg = cfg.MODEL.DECODER
        model_cfg = cfg.MODEL

        return {
            # Encoder params
            "enc_in_channels": enc_cfg.IN_CHANNELS,
            "enc_latent_channels": enc_cfg.LATENT_CHANNELS,
            "enc_num_res_blocks": enc_cfg.NUM_RES_BLOCKS,
            "enc_num_res_blocks_middle": enc_cfg.NUM_RES_BLOCKS_MIDDLE,
            "enc_channels": list(enc_cfg.CHANNELS),
            "enc_norm_type": enc_cfg.NORM_TYPE,
            "enc_use_fp16": enc_cfg.USE_FP16,
            "enc_ckpt_path": enc_cfg.get("CKPT_PATH", None),
            # Decoder params
            "dec_out_channels": dec_cfg.OUT_CHANNELS,
            "dec_latent_channels": dec_cfg.LATENT_CHANNELS,
            "dec_num_res_blocks": dec_cfg.NUM_RES_BLOCKS,
            "dec_num_res_blocks_middle": dec_cfg.NUM_RES_BLOCKS_MIDDLE,
            "dec_channels": list(dec_cfg.CHANNELS),
            "dec_norm_type": dec_cfg.NORM_TYPE,
            "dec_reshape_input_to_cube": dec_cfg.RESHAPE_INPUT_TO_CUBE,
            "dec_use_fp16": dec_cfg.USE_FP16,
            "dec_ckpt_path": dec_cfg.get("CKPT_PATH", None),
            "freeze_decoder": dec_cfg.get("FREEZE", True),
        }

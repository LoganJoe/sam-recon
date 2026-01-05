"""
SparseStructureVAELoss: Loss function for Sparse Structure VAE training.

Combines:
1. Reconstruction loss (BCE, L1, or Dice)
2. KL divergence with beta warmup
3. Cycle consistency loss (optional)
4. Latent adapter regularization (optional)
"""

from typing import Any, Dict, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from coach_pl.configuration import configurable
from coach_pl.criterion import CRITERION_REGISTRY


@CRITERION_REGISTRY.register()
class SparseStructureVAELoss(nn.Module):
    """
    Loss function for Sparse Structure VAE training.

    Total loss = recon_weight * recon_loss
               + beta(t) * kl_weight * kl_loss
               + cycle_weight * cycle_loss
               + adapter_reg_weight * adapter_reg

    where beta(t) follows a warmup schedule from 0 to 1.
    """

    @configurable
    def __init__(
        self,
        recon_loss_type: Literal["bce", "l1", "dice"] = "bce",
        recon_weight: float = 1.0,
        kl_weight: float = 1e-4,
        # Logging
        log_iou: bool = True,
    ):
        """
        Initialize the loss function.

        Args:
            recon_loss_type: Type of reconstruction loss ("bce", "l1", "dice")
            recon_weight: Weight for reconstruction loss
            kl_weight: Weight for KL divergence loss (after warmup)
            beta_warmup_epochs: Number of epochs for beta warmup
            beta_start: Initial beta value (0 = no KL at start)
            beta_end: Final beta value
            use_cycle_loss: Whether to use cycle consistency loss
            cycle_weight: Weight for cycle consistency loss
            adapter_reg_weight: Weight for adapter regularization
            log_iou: Whether to compute and log IoU metric
        """
        super().__init__()
        self.recon_loss_type = recon_loss_type
        self.recon_weight = recon_weight
        self.kl_weight = kl_weight
        self.log_iou = log_iou

        # Current epoch (will be updated by module)
        self.current_epoch = 0

    def compute_recon_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute reconstruction loss.

        Args:
            logits: (B, 1, R, R, R) reconstruction logits
            target: (B, 1, R, R, R) ground truth voxel

        Returns:
            Scalar reconstruction loss
        """
        if self.recon_loss_type == "bce":
            # Binary cross entropy loss
            return F.binary_cross_entropy_with_logits(
                logits, target.float(), reduction="mean"
            )

        elif self.recon_loss_type == "l1":
            # L1 loss on sigmoid outputs
            return F.l1_loss(F.sigmoid(logits), target.float(), reduction="mean")

        elif self.recon_loss_type == "dice":
            # Dice loss
            logits = F.sigmoid(logits)
            return 1 - (2 * (logits * target.float()).sum() + 1) / (logits.sum() + target.float().sum() + 1)

        else:
            raise ValueError(f"Unknown reconstruction loss type: {self.recon_loss_type}")

    def compute_kl_loss(
        self,
        mean: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute KL divergence loss.

        KL(q(z|x) || p(z)) where:
        - q(z|x) = N(mean, exp(logvar))
        - p(z) = N(0, 1)

        Args:
            mean: (B, C, D, H, W) latent mean
            logvar: (B, C, D, H, W) latent log variance

        Returns:
            Scalar KL divergence loss
        """
        # KL divergence: 0.5 * sum(mu^2 + exp(logvar) - logvar - 1)
        kl = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        return kl

    def compute_iou(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """
        Compute Intersection over Union (IoU) metric.

        Args:
            logits: (B, 1, R, R, R) reconstruction logits
            target: (B, 1, R, R, R) ground truth voxel
            threshold: Threshold for binarization

        Returns:
            Scalar IoU value
        """
        pred = (torch.sigmoid(logits) > threshold).float()
        target = target.float()

        intersection = (pred * target).sum()
        union = ((pred + target) > 0).float().sum()

        iou = intersection / (union + 1e-6)
        return iou

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        model: Optional[nn.Module] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total loss.

        Args:
            outputs: Model outputs containing:
                - logits: (B, 1, R, R, R) reconstruction logits
                - mean: (B, C, D, H, W) latent mean
                - logvar: (B, C, D, H, W) latent log variance
            batch: Input batch containing:
                - ss: (B, 1, R, R, R) ground truth voxel
            model: Optional model reference for cycle loss and adapter reg

        Returns:
            Dictionary containing all loss components
        """
        logits = outputs["logits"]
        mean = outputs["mean"]
        logvar = outputs["logvar"]
        target = batch["ss"]

        # Compute losses
        recon_loss = self.compute_recon_loss(logits, target)
        kl_loss = self.compute_kl_loss(mean, logvar)

        # Total loss starts with reconstruction and KL
        total_loss = self.recon_weight * recon_loss + self.kl_weight * kl_loss

        loss_dict = {
            "total": total_loss,
            "recon": recon_loss,
            "kl": kl_loss,
        }

        # Compute IoU for logging
        if self.log_iou:
            with torch.no_grad():
                iou = self.compute_iou(logits, target)
                loss_dict["iou"] = iou

        return loss_dict

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Dict[str, Any]:
        """Extract parameters from config."""
        crit_cfg = cfg.CRITERION
        return {
            "recon_loss_type": crit_cfg.get("RECON_LOSS_TYPE", "bce"),
            "recon_weight": crit_cfg.get("RECON_WEIGHT", 1.0),
            "kl_weight": crit_cfg.get("KL_WEIGHT", 1e-4),
            "log_iou": crit_cfg.get("LOG_IOU", True),
        }

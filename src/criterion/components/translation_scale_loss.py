"""
TranslationScaleLoss: L1/L2 loss on translation and scale vectors.

Computes losses for translation (3D position) and scale (3D scaling factors)
with support for different loss types and optional log-space scale loss.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TranslationScaleLoss(nn.Module):
    """
    Combined loss for translation and scale vectors.

    Supports:
    - L1 (smooth_l1) or L2 (mse) loss types
    - Optional log-space loss for scale (helps with scale-invariance)
    - Separate weighting for translation and scale components
    - Optional trans_scale (translation magnitude) loss

    Args:
        translation_loss_type: Loss type for translation ('l1', 'l2', 'smooth_l1')
        scale_loss_type: Loss type for scale ('l1', 'l2', 'smooth_l1')
        use_log_scale: If True, compute loss in log-space for scale
        reduction: Reduction method ('mean', 'sum', 'none')
        smooth_l1_beta: Beta parameter for smooth L1 loss
    """

    def __init__(
        self,
        translation_loss_type: str = "l1",
        scale_loss_type: str = "l1",
        use_log_scale: bool = False,
        reduction: str = "mean",
        smooth_l1_beta: float = 1.0,
    ):
        super().__init__()
        self.translation_loss_type = translation_loss_type
        self.scale_loss_type = scale_loss_type
        self.use_log_scale = use_log_scale
        self.reduction = reduction
        self.smooth_l1_beta = smooth_l1_beta

    def _compute_loss(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        loss_type: str,
    ) -> torch.Tensor:
        """Compute element-wise loss based on type."""
        if loss_type == "l1":
            return F.l1_loss(pred, gt, reduction="none")
        elif loss_type == "l2" or loss_type == "mse":
            return F.mse_loss(pred, gt, reduction="none")
        elif loss_type == "smooth_l1":
            return F.smooth_l1_loss(
                pred, gt, reduction="none", beta=self.smooth_l1_beta
            )
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def translation_loss(
        self,
        pred_trans: torch.Tensor,
        gt_trans: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute translation loss.

        Args:
            pred_trans: (*, 3) predicted translation
            gt_trans: (*, 3) ground truth translation
            mask: Optional (*,) boolean mask for valid samples

        Returns:
            Translation loss value
        """
        loss = self._compute_loss(pred_trans, gt_trans, self.translation_loss_type)
        loss = loss.sum(dim=-1)  # Sum over 3D dimension

        # Apply mask
        if mask is not None:
            loss = loss * mask.float()

        # Apply reduction
        if self.reduction == "none":
            return loss
        elif self.reduction == "sum":
            if mask is not None:
                return loss.sum() / mask.float().sum().clamp(min=1.0)
            return loss.sum()
        else:  # mean
            if mask is not None:
                return loss.sum() / mask.float().sum().clamp(min=1.0)
            return loss.mean()

    def scale_loss(
        self,
        pred_scale: torch.Tensor,
        gt_scale: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute scale loss.

        Args:
            pred_scale: (*, 3) predicted scale
            gt_scale: (*, 3) ground truth scale
            mask: Optional (*,) boolean mask for valid samples

        Returns:
            Scale loss value
        """
        if self.use_log_scale:
            # Log-space loss for better scale-invariance
            eps = 1e-6
            pred_log = torch.log(pred_scale.abs() + eps)
            gt_log = torch.log(gt_scale.abs() + eps)
            loss = self._compute_loss(pred_log, gt_log, self.scale_loss_type)
        else:
            loss = self._compute_loss(pred_scale, gt_scale, self.scale_loss_type)

        loss = loss.sum(dim=-1)  # Sum over 3D dimension

        # Apply mask
        if mask is not None:
            loss = loss * mask.float()

        # Apply reduction
        if self.reduction == "none":
            return loss
        elif self.reduction == "sum":
            if mask is not None:
                return loss.sum() / mask.float().sum().clamp(min=1.0)
            return loss.sum()
        else:  # mean
            if mask is not None:
                return loss.sum() / mask.float().sum().clamp(min=1.0)
            return loss.mean()

    def trans_scale_loss(
        self,
        pred_trans_scale: torch.Tensor,
        gt_trans_scale: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute translation scale (magnitude) loss.

        Used when translation is decomposed into unit direction and magnitude.

        Args:
            pred_trans_scale: (*, 1) predicted translation magnitude
            gt_trans_scale: (*, 1) ground truth translation magnitude
            mask: Optional (*,) boolean mask for valid samples

        Returns:
            Translation scale loss value
        """
        if self.use_log_scale:
            eps = 1e-6
            pred_log = torch.log(pred_trans_scale.abs() + eps)
            gt_log = torch.log(gt_trans_scale.abs() + eps)
            loss = self._compute_loss(pred_log, gt_log, self.scale_loss_type)
        else:
            loss = self._compute_loss(
                pred_trans_scale, gt_trans_scale, self.scale_loss_type
            )

        loss = loss.squeeze(-1)  # Remove last dimension

        # Apply mask
        if mask is not None:
            loss = loss * mask.float()

        # Apply reduction
        if self.reduction == "none":
            return loss
        elif self.reduction == "sum":
            if mask is not None:
                return loss.sum() / mask.float().sum().clamp(min=1.0)
            return loss.sum()
        else:  # mean
            if mask is not None:
                return loss.sum() / mask.float().sum().clamp(min=1.0)
            return loss.mean()

    def forward(
        self,
        pred_trans: Optional[torch.Tensor] = None,
        gt_trans: Optional[torch.Tensor] = None,
        pred_scale: Optional[torch.Tensor] = None,
        gt_scale: Optional[torch.Tensor] = None,
        pred_trans_scale: Optional[torch.Tensor] = None,
        gt_trans_scale: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute translation and scale losses.

        Args:
            pred_trans: (*, 3) predicted translation
            gt_trans: (*, 3) ground truth translation
            pred_scale: (*, 3) predicted scale
            gt_scale: (*, 3) ground truth scale
            pred_trans_scale: (*, 1) predicted translation magnitude
            gt_trans_scale: (*, 1) ground truth translation magnitude
            mask: Optional (*,) boolean mask for valid samples

        Returns:
            Dictionary with 'translation', 'scale', and 'trans_scale' losses
        """
        losses = {}

        if pred_trans is not None and gt_trans is not None:
            losses["translation"] = self.translation_loss(pred_trans, gt_trans, mask)
        else:
            device = (
                pred_scale.device
                if pred_scale is not None
                else pred_trans_scale.device
            )
            losses["translation"] = torch.tensor(0.0, device=device)

        if pred_scale is not None and gt_scale is not None:
            losses["scale"] = self.scale_loss(pred_scale, gt_scale, mask)
        else:
            device = (
                pred_trans.device
                if pred_trans is not None
                else pred_trans_scale.device
            )
            losses["scale"] = torch.tensor(0.0, device=device)

        if pred_trans_scale is not None and gt_trans_scale is not None:
            losses["trans_scale"] = self.trans_scale_loss(
                pred_trans_scale, gt_trans_scale, mask
            )
        else:
            device = pred_trans.device if pred_trans is not None else pred_scale.device
            losses["trans_scale"] = torch.tensor(0.0, device=device)

        return losses

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"translation_loss_type={self.translation_loss_type}, "
            f"scale_loss_type={self.scale_loss_type}, "
            f"use_log_scale={self.use_log_scale}, "
            f"reduction={self.reduction})"
        )

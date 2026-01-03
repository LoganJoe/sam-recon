"""
IoULoss: Intersection over Union loss for voxel grids.

Computes the IoU (Jaccard index) between predicted and ground truth
voxel occupancy grids, and returns 1 - IoU as a loss.

Supports both hard (binary) and soft (probabilistic) IoU computation.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def voxel_iou(
    pred_voxel: torch.Tensor,
    gt_voxel: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """
    Compute IoU between predicted and ground truth voxel grids.

    IoU = intersection / union = |A ∩ B| / |A ∪ B|

    Args:
        pred_voxel: (B, R, R, R) or (B, 1, R, R, R) predicted voxel occupancy
        gt_voxel: (B, R, R, R) or (B, 1, R, R, R) ground truth voxel occupancy
        threshold: Threshold for binarizing predictions (for hard IoU)
        smooth: Smoothing factor for numerical stability

    Returns:
        (B,) IoU scores per sample
    """
    # Ensure 4D: (B, R, R, R)
    if pred_voxel.ndim == 5:
        pred_voxel = pred_voxel.squeeze(1)
    if gt_voxel.ndim == 5:
        gt_voxel = gt_voxel.squeeze(1)

    # Binarize predictions
    pred_binary = (pred_voxel > threshold).float()
    gt_binary = (gt_voxel > threshold).float()

    # Flatten spatial dimensions
    B = pred_binary.shape[0]
    pred_flat = pred_binary.view(B, -1)  # (B, R^3)
    gt_flat = gt_binary.view(B, -1)  # (B, R^3)

    # Compute intersection and union
    intersection = (pred_flat * gt_flat).sum(dim=1)  # (B,)
    union = pred_flat.sum(dim=1) + gt_flat.sum(dim=1) - intersection  # (B,)

    # IoU with smoothing
    iou = (intersection + smooth) / (union + smooth)

    return iou


def soft_voxel_iou(
    pred_voxel: torch.Tensor,
    gt_voxel: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """
    Compute soft/differentiable IoU between voxel grids.

    Uses probabilistic intersection/union for differentiability:
    - Soft intersection: sum(pred * gt)
    - Soft union: sum(pred) + sum(gt) - soft_intersection

    Args:
        pred_voxel: (B, R, R, R) predicted voxel occupancy (probabilities in [0, 1])
        gt_voxel: (B, R, R, R) ground truth voxel occupancy
        smooth: Smoothing factor

    Returns:
        (B,) soft IoU scores per sample
    """
    # Ensure 4D: (B, R, R, R)
    if pred_voxel.ndim == 5:
        pred_voxel = pred_voxel.squeeze(1)
    if gt_voxel.ndim == 5:
        gt_voxel = gt_voxel.squeeze(1)

    # Clamp predictions to [0, 1]
    pred_voxel = pred_voxel.clamp(0, 1)
    gt_voxel = gt_voxel.clamp(0, 1)

    # Flatten spatial dimensions
    B = pred_voxel.shape[0]
    pred_flat = pred_voxel.view(B, -1)  # (B, R^3)
    gt_flat = gt_voxel.view(B, -1)  # (B, R^3)

    # Soft intersection and union
    intersection = (pred_flat * gt_flat).sum(dim=1)  # (B,)
    union = pred_flat.sum(dim=1) + gt_flat.sum(dim=1) - intersection  # (B,)

    # Soft IoU
    iou = (intersection + smooth) / (union + smooth)

    return iou


def dice_coefficient(
    pred_voxel: torch.Tensor,
    gt_voxel: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """
    Compute Dice coefficient (F1 score) between voxel grids.

    Dice = 2 * |A ∩ B| / (|A| + |B|)

    Related to IoU: Dice = 2 * IoU / (1 + IoU)

    Args:
        pred_voxel: (B, R, R, R) predicted voxel occupancy
        gt_voxel: (B, R, R, R) ground truth voxel occupancy
        smooth: Smoothing factor

    Returns:
        (B,) Dice scores per sample
    """
    if pred_voxel.ndim == 5:
        pred_voxel = pred_voxel.squeeze(1)
    if gt_voxel.ndim == 5:
        gt_voxel = gt_voxel.squeeze(1)

    pred_voxel = pred_voxel.clamp(0, 1)
    gt_voxel = gt_voxel.clamp(0, 1)

    B = pred_voxel.shape[0]
    pred_flat = pred_voxel.view(B, -1)
    gt_flat = gt_voxel.view(B, -1)

    intersection = (pred_flat * gt_flat).sum(dim=1)
    dice = (2 * intersection + smooth) / (pred_flat.sum(dim=1) + gt_flat.sum(dim=1) + smooth)

    return dice


class VoxelIoULoss(nn.Module):
    """
    IoU loss for voxel occupancy grids.

    Computes 1 - IoU as a loss, where IoU is the intersection over union
    between predicted and ground truth voxel grids.

    Supports:
    - Hard IoU: Binary thresholding before computing IoU
    - Soft IoU: Differentiable probabilistic IoU
    - Dice loss: Alternative formulation (2*intersection / (sum_pred + sum_gt))

    Args:
        loss_type: Type of loss ('iou', 'soft_iou', 'dice')
        threshold: Threshold for binarizing (only for hard IoU)
        reduction: Reduction method ('mean', 'sum', 'none')
        smooth: Smoothing factor for numerical stability
    """

    def __init__(
        self,
        loss_type: str = "soft_iou",
        threshold: float = 0.5,
        reduction: str = "mean",
        smooth: float = 1e-6,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.threshold = threshold
        self.reduction = reduction
        self.smooth = smooth

        if loss_type not in ("iou", "soft_iou", "dice"):
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def forward(
        self,
        pred_voxel: torch.Tensor,
        gt_voxel: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute voxel IoU loss.

        Args:
            pred_voxel: (B, R, R, R) or (B, 1, R, R, R) predicted voxel occupancy
            gt_voxel: (B, R, R, R) or (B, 1, R, R, R) ground truth voxel occupancy
            mask: Optional (B,) boolean mask for valid samples

        Returns:
            IoU loss (1 - IoU)
        """
        # Compute IoU/Dice scores
        if self.loss_type == "iou":
            scores = voxel_iou(pred_voxel, gt_voxel, self.threshold, self.smooth)
        elif self.loss_type == "soft_iou":
            scores = soft_voxel_iou(pred_voxel, gt_voxel, self.smooth)
        else:  # dice
            scores = dice_coefficient(pred_voxel, gt_voxel, self.smooth)

        # Convert to loss (1 - score)
        loss = 1.0 - scores

        # Apply mask
        if mask is not None:
            loss = loss * mask.float()

        # Reduction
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

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"loss_type={self.loss_type}, "
            f"threshold={self.threshold}, "
            f"reduction={self.reduction})"
        )


class BinaryCrossEntropyVoxelLoss(nn.Module):
    """
    Binary Cross-Entropy loss for voxel occupancy.

    Alternative to IoU loss that treats each voxel as an independent
    binary classification problem.

    Args:
        reduction: Reduction method ('mean', 'sum', 'none')
        pos_weight: Weight for positive class (occupied voxels)
        label_smoothing: Label smoothing factor
    """

    def __init__(
        self,
        reduction: str = "mean",
        pos_weight: Optional[float] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.reduction = reduction
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(
        self,
        pred_voxel: torch.Tensor,
        gt_voxel: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute BCE loss for voxels.

        Args:
            pred_voxel: (B, R, R, R) predicted voxel logits or probabilities
            gt_voxel: (B, R, R, R) ground truth voxel occupancy

        Returns:
            BCE loss
        """
        # Ensure same shape
        if pred_voxel.ndim == 5:
            pred_voxel = pred_voxel.squeeze(1)
        if gt_voxel.ndim == 5:
            gt_voxel = gt_voxel.squeeze(1)

        # Apply label smoothing
        if self.label_smoothing > 0:
            gt_voxel = gt_voxel * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        # Prepare pos_weight
        pos_weight = None
        if self.pos_weight is not None:
            pos_weight = torch.tensor([self.pos_weight], device=pred_voxel.device)

        # Compute BCE loss
        loss = F.binary_cross_entropy_with_logits(
            pred_voxel, gt_voxel,
            pos_weight=pos_weight,
            reduction=self.reduction,
        )

        return loss

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"reduction={self.reduction}, "
            f"pos_weight={self.pos_weight}, "
            f"label_smoothing={self.label_smoothing})"
        )

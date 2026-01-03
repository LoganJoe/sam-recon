"""
ShapeLoss: MSE loss on shape tokens.

Computes the mean squared error between predicted and ground truth shape tokens.
Supports optional masking for variable-length sequences.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShapeLoss(nn.Module):
    """
    MSE loss on shape tokens.

    Computes element-wise MSE between predicted and ground truth shape tokens,
    with optional support for:
    - Per-token weighting
    - Masking for variable-length sequences
    - Huber loss variant for robustness

    Args:
        reduction: Reduction method ('mean', 'sum', 'none')
        use_huber: If True, use Huber loss instead of MSE for robustness
        huber_delta: Delta parameter for Huber loss
    """

    def __init__(
        self,
        reduction: str = "mean",
        use_huber: bool = False,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.reduction = reduction
        self.use_huber = use_huber
        self.huber_delta = huber_delta

    def forward(
        self,
        pred_shape: torch.Tensor,
        gt_shape: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute shape token reconstruction loss.

        Args:
            pred_shape: (B, N, C) predicted global shape tokens
                        or (B, V, N, C) for per-view predictions
            gt_shape: (B, N, C) ground truth shape tokens
                      or (B, V, N, C) matching pred_shape shape
            mask: Optional (B, N) or (B, V, N) boolean mask for valid tokens
            weight: Optional (B, N) or (B, V, N) per-token weights

        Returns:
            Scalar loss value (or per-sample if reduction='none')
        """
        # Compute element-wise loss
        if self.use_huber:
            loss = F.huber_loss(
                pred_shape, gt_shape, reduction="none", delta=self.huber_delta
            )
        else:
            loss = F.mse_loss(pred_shape, gt_shape, reduction="none")

        # Apply mask if provided
        if mask is not None:
            # Expand mask to match loss shape
            while mask.dim() < loss.dim():
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(loss)
            loss = loss * mask.float()

        # Apply weights if provided
        if weight is not None:
            while weight.dim() < loss.dim():
                weight = weight.unsqueeze(-1)
            weight = weight.expand_as(loss)
            loss = loss * weight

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

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"reduction={self.reduction}, "
            f"use_huber={self.use_huber}, "
            f"huber_delta={self.huber_delta})"
        )

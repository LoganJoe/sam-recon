"""
FusionLossVoxel: Loss function for Voxel Model training.

Supervises transformed voxels with:
- IoU Loss: soft_iou/iou/dice between predicted and GT voxels
- Chamfer Distance Loss: optional CD loss on extracted point clouds
"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig

from coach_pl.configuration import configurable
from coach_pl.criterion import CRITERION_REGISTRY

from .components import (
    VoxelIoULoss,
    ChamferDistanceLoss,
)


@CRITERION_REGISTRY.register()
class FusionLossVoxel(nn.Module):
    """
    Loss function for Voxel Model training.

    Supervises transformed voxels with geometric losses.

    Components:
    - IoU Loss: Intersection over Union between predicted and GT voxels
    - Chamfer Distance Loss: Optional CD loss on point clouds extracted from voxels

    The total loss is a weighted sum of all components.
    """

    @configurable
    def __init__(
        self,
        # IoU loss
        iou_weight: float = 1.0,
        iou_loss_type: str = "soft_iou",
        iou_threshold: float = 0.5,
        # Chamfer distance loss
        chamfer_weight: float = 0.0,
        chamfer_loss_type: str = "l2",
        chamfer_bidirectional: bool = True,
        # Point cloud sampling for CD
        num_cd_points: int = 4096,
    ):
        """
        Initialize FusionLossVoxel.

        Args:
            iou_weight: Weight for IoU loss
            iou_loss_type: Type of IoU loss ('iou', 'soft_iou', 'dice')
            iou_threshold: Threshold for hard IoU binarization
            chamfer_weight: Weight for Chamfer distance loss
            chamfer_loss_type: Type of Chamfer loss ('l1', 'l2')
            chamfer_bidirectional: Whether to use bidirectional CD
            num_cd_points: Number of points to sample from voxels for CD
        """
        super().__init__()

        # Store weights
        self.iou_weight = iou_weight
        self.chamfer_weight = chamfer_weight
        self.num_cd_points = num_cd_points

        # Store loss types
        self.iou_loss_type = iou_loss_type
        self.chamfer_loss_type = chamfer_loss_type

        # IoU loss
        self.iou_loss_fn = VoxelIoULoss(
            loss_type=iou_loss_type,
            threshold=iou_threshold,
            reduction="mean",
        )

        # Chamfer distance loss (optional)
        if chamfer_weight > 0:
            self.chamfer_loss_fn = ChamferDistanceLoss(
                loss_type=chamfer_loss_type,
                point_reduction="mean",
                batch_reduction="mean",
                bidirectional=chamfer_bidirectional,
            )
        else:
            self.chamfer_loss_fn = None

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Dict[str, Any]:
        """Extract parameters from config."""
        crit_cfg = getattr(cfg, "CRITERION", cfg)
        return {
            "iou_weight": crit_cfg.get("IOU_WEIGHT", 1.0),
            "iou_loss_type": crit_cfg.get("IOU_LOSS_TYPE", "soft_iou"),
            "iou_threshold": crit_cfg.get("IOU_THRESHOLD", 0.5),
            "chamfer_weight": crit_cfg.get("CHAMFER_WEIGHT", 0.0),
            "chamfer_loss_type": crit_cfg.get("CHAMFER_LOSS_TYPE", "l2"),
            "chamfer_bidirectional": crit_cfg.get("CHAMFER_BIDIRECTIONAL", True),
            "num_cd_points": crit_cfg.get("NUM_CD_POINTS", 4096),
        }

    def iou_loss(
        self,
        pred_voxel: torch.Tensor,
        gt_voxel: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute IoU loss between predicted and ground truth voxels.

        Args:
            pred_voxel: (B, 1, R, R, R) or (B, R, R, R) predicted voxel
            gt_voxel: (B, 1, R, R, R) or (B, R, R, R) ground truth voxel

        Returns:
            Scalar IoU loss (1 - IoU)
        """
        return self.iou_loss_fn(pred_voxel, gt_voxel)

    def chamfer_loss(
        self,
        pred_points: torch.Tensor,
        gt_points: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Chamfer distance loss between point clouds.

        Args:
            pred_points: (B, N, 3) predicted point cloud
            gt_points: (B, M, 3) ground truth point cloud

        Returns:
            Scalar Chamfer distance
        """
        if self.chamfer_loss_fn is None:
            return torch.tensor(0.0, device=pred_points.device)
        return self.chamfer_loss_fn(pred_points, gt_points)

    def _voxel_to_points(
        self,
        voxel: torch.Tensor,
        num_points: int,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """
        Extract point cloud from voxel grid.

        Samples or pads points to ensure consistent size across batches.

        Args:
            voxel: (B, 1, R, R, R) or (B, R, R, R) voxel occupancy
            num_points: number of points to extract per batch
            threshold: occupancy threshold

        Returns:
            (B, num_points, 3) point cloud with coords in [-0.5, 0.5]
        """
        # Ensure 4D (B, R, R, R)
        if voxel.ndim == 5:
            voxel = voxel.squeeze(1)

        B = voxel.shape[0]
        R = voxel.shape[-1]
        device = voxel.device
        dtype = voxel.dtype

        # Threshold to get occupied mask
        occupied = voxel > threshold  # (B, R, R, R)

        points_list = []
        for b in range(B):
            # Get coordinates of occupied voxels
            coords = torch.nonzero(occupied[b], as_tuple=False).float()  # (N, 3)

            # Normalize to [-0.5, 0.5]
            coords = (coords + 0.5) / R - 0.5

            N = coords.shape[0]
            if N >= num_points:
                # Randomly sample num_points
                indices = torch.randperm(N, device=device)[:num_points]
                coords = coords[indices]
            elif N > 0:
                # Pad with random duplicates of existing points
                pad_indices = torch.randint(0, N, (num_points - N,), device=device)
                coords = torch.cat([coords, coords[pad_indices]], dim=0)
            else:
                # No occupied voxels, return zeros
                coords = torch.zeros(num_points, 3, device=device, dtype=dtype)

            points_list.append(coords)

        return torch.stack(points_list, dim=0)  # (B, num_points, 3)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all voxel loss components.

        Args:
            outputs: Model outputs dictionary containing:
                - pred_voxel_transformed: (B, 1, 64, 64, 64) transformed voxel
            batch: Input batch with ground truth:
                - gt_voxel: (B, 1, 64, 64, 64) or (B, 64, 64, 64) ground truth voxel

        Returns:
            Dictionary of loss components including 'total'
        """
        losses = {}

        # Get predicted voxel
        if "pred_voxel_transformed" not in outputs:
            raise KeyError(
                "Expected 'pred_voxel_transformed' in outputs. "
                "Make sure you're using MoTFusionModelVoxel."
            )

        pred_voxel = outputs["pred_voxel_transformed"]
        device = pred_voxel.device

        # Get ground truth voxel
        if "gt_voxel" not in batch:
            raise KeyError(
                "Expected 'gt_voxel' in batch. "
                "Make sure dataset provides ground truth voxels."
            )

        gt_voxel = batch["gt_voxel"]

        # Ensure same shape
        if gt_voxel.ndim == 4:
            gt_voxel = gt_voxel.unsqueeze(1)
        if pred_voxel.ndim == 4:
            pred_voxel = pred_voxel.unsqueeze(1)

        # IoU loss
        losses["iou"] = self.iou_loss(pred_voxel, gt_voxel)

        # Chamfer distance loss (optional)
        if self.chamfer_weight > 0 and self.chamfer_loss_fn is not None:
            pred_points = self._voxel_to_points(
                pred_voxel, self.num_cd_points
            )
            gt_points = self._voxel_to_points(
                gt_voxel, self.num_cd_points
            )
            losses["chamfer"] = self.chamfer_loss(pred_points, gt_points)
        else:
            losses["chamfer"] = torch.tensor(0.0, device=device)

        # Compute weighted total loss
        losses["total"] = (
            self.iou_weight * losses["iou"]
            + self.chamfer_weight * losses["chamfer"]
        )

        return losses

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  iou_weight={self.iou_weight},\n"
            f"  iou_loss_type={self.iou_loss_type},\n"
            f"  chamfer_weight={self.chamfer_weight},\n"
            f"  chamfer_loss_type={self.chamfer_loss_type},\n"
            f"  num_cd_points={self.num_cd_points}\n"
            f")"
        )

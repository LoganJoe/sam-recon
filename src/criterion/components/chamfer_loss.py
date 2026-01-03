"""
ChamferDistanceLoss: Chamfer distance loss between point clouds.

Computes the symmetric Chamfer distance between predicted and ground truth
point clouds, which is the sum of squared distances from each point in one
set to its nearest neighbor in the other set.

Reference:
- "A Point Set Generation Network for 3D Object Reconstruction from a Single Image"
  Fan et al., CVPR 2017
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def chamfer_distance(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    point_reduction: str = "mean",
    batch_reduction: str = "mean",
    bidirectional: bool = True,
    return_components: bool = False,
) -> torch.Tensor:
    """
    Compute Chamfer distance between two point clouds.

    For each point in pred, find nearest neighbor in gt (and vice versa).
    CD = (1/|P|) * sum_{p in P} min_{q in Q} ||p - q||^2
       + (1/|Q|) * sum_{q in Q} min_{p in P} ||q - p||^2

    Args:
        pred_points: (B, N, 3) predicted point cloud
        gt_points: (B, M, 3) ground truth point cloud
        point_reduction: Reduction over points ('mean', 'sum')
        batch_reduction: Reduction over batch ('mean', 'sum', 'none')
        bidirectional: If True, compute symmetric CD; otherwise only pred->gt
        return_components: If True, return (total, pred_to_gt, gt_to_pred)

    Returns:
        Chamfer distance (scalar or per-batch if batch_reduction='none')
    """
    # Compute pairwise distances: (B, N, M)
    # ||p - q||^2 = ||p||^2 + ||q||^2 - 2 * p.q
    pred_sq = (pred_points ** 2).sum(dim=-1, keepdim=True)  # (B, N, 1)
    gt_sq = (gt_points ** 2).sum(dim=-1, keepdim=True)  # (B, M, 1)
    cross = torch.bmm(pred_points, gt_points.transpose(-1, -2))  # (B, N, M)

    # (B, N, M) pairwise squared distances
    dist_sq = pred_sq + gt_sq.transpose(-1, -2) - 2 * cross

    # Clamp for numerical stability
    dist_sq = dist_sq.clamp(min=0)

    # pred -> gt: for each pred point, find nearest gt
    min_dist_pred_to_gt, _ = dist_sq.min(dim=-1)  # (B, N)

    # gt -> pred: for each gt point, find nearest pred
    if bidirectional:
        min_dist_gt_to_pred, _ = dist_sq.min(dim=-2)  # (B, M)
    else:
        min_dist_gt_to_pred = torch.zeros_like(min_dist_pred_to_gt[:, :1])

    # Reduce over points
    if point_reduction == "mean":
        cd_pred_to_gt = min_dist_pred_to_gt.mean(dim=-1)  # (B,)
        cd_gt_to_pred = min_dist_gt_to_pred.mean(dim=-1) if bidirectional else torch.zeros_like(cd_pred_to_gt)
    else:  # sum
        cd_pred_to_gt = min_dist_pred_to_gt.sum(dim=-1)
        cd_gt_to_pred = min_dist_gt_to_pred.sum(dim=-1) if bidirectional else torch.zeros_like(cd_pred_to_gt)

    # Total Chamfer distance
    chamfer = cd_pred_to_gt + cd_gt_to_pred

    # Reduce over batch
    if batch_reduction == "mean":
        chamfer = chamfer.mean()
        cd_pred_to_gt = cd_pred_to_gt.mean()
        cd_gt_to_pred = cd_gt_to_pred.mean()
    elif batch_reduction == "sum":
        chamfer = chamfer.sum()
        cd_pred_to_gt = cd_pred_to_gt.sum()
        cd_gt_to_pred = cd_gt_to_pred.sum()

    if return_components:
        return chamfer, cd_pred_to_gt, cd_gt_to_pred
    return chamfer


def chamfer_distance_l1(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    point_reduction: str = "mean",
    batch_reduction: str = "mean",
    bidirectional: bool = True,
) -> torch.Tensor:
    """
    Compute Chamfer distance using L1 norm instead of L2.

    Args:
        pred_points: (B, N, 3) predicted point cloud
        gt_points: (B, M, 3) ground truth point cloud
        point_reduction: Reduction over points ('mean', 'sum')
        batch_reduction: Reduction over batch ('mean', 'sum', 'none')
        bidirectional: If True, compute symmetric CD

    Returns:
        L1 Chamfer distance
    """
    B, N, _ = pred_points.shape
    M = gt_points.shape[1]

    # Compute pairwise L1 distances using broadcasting
    # pred_points: (B, N, 1, 3), gt_points: (B, 1, M, 3)
    diff = pred_points.unsqueeze(2) - gt_points.unsqueeze(1)  # (B, N, M, 3)
    dist = diff.abs().sum(dim=-1)  # (B, N, M)

    # pred -> gt
    min_dist_pred_to_gt, _ = dist.min(dim=-1)  # (B, N)

    # gt -> pred
    if bidirectional:
        min_dist_gt_to_pred, _ = dist.min(dim=-2)  # (B, M)
    else:
        min_dist_gt_to_pred = torch.zeros(B, 1, device=pred_points.device)

    # Reduce
    if point_reduction == "mean":
        cd_pred = min_dist_pred_to_gt.mean(dim=-1)
        cd_gt = min_dist_gt_to_pred.mean(dim=-1) if bidirectional else torch.zeros_like(cd_pred)
    else:
        cd_pred = min_dist_pred_to_gt.sum(dim=-1)
        cd_gt = min_dist_gt_to_pred.sum(dim=-1) if bidirectional else torch.zeros_like(cd_pred)

    chamfer = cd_pred + cd_gt

    if batch_reduction == "mean":
        return chamfer.mean()
    elif batch_reduction == "sum":
        return chamfer.sum()
    return chamfer


class ChamferDistanceLoss(nn.Module):
    """
    Chamfer Distance loss for point cloud comparison.

    Computes the symmetric Chamfer distance between predicted and ground truth
    point clouds. Supports both L1 and L2 distance variants.

    Args:
        loss_type: Distance metric ('l2' for squared L2, 'l1' for L1)
        point_reduction: Reduction over points ('mean', 'sum')
        batch_reduction: Reduction over batch ('mean', 'sum', 'none')
        bidirectional: If True, compute symmetric CD
        normalize_points: If True, normalize point clouds to unit sphere before computing
    """

    def __init__(
        self,
        loss_type: str = "l2",
        point_reduction: str = "mean",
        batch_reduction: str = "mean",
        bidirectional: bool = True,
        normalize_points: bool = False,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.point_reduction = point_reduction
        self.batch_reduction = batch_reduction
        self.bidirectional = bidirectional
        self.normalize_points = normalize_points

        if loss_type not in ("l1", "l2"):
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def _normalize(self, points: torch.Tensor) -> torch.Tensor:
        """Normalize point cloud to unit sphere."""
        centroid = points.mean(dim=1, keepdim=True)
        points = points - centroid
        max_dist = points.norm(dim=-1, keepdim=True).max(dim=1, keepdim=True)[0]
        points = points / (max_dist + 1e-8)
        return points

    def forward(
        self,
        pred_points: torch.Tensor,
        gt_points: torch.Tensor,
        pred_mask: Optional[torch.Tensor] = None,
        gt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute Chamfer distance loss.

        Args:
            pred_points: (B, N, 3) predicted point cloud
            gt_points: (B, M, 3) ground truth point cloud
            pred_mask: Optional (B, N) boolean mask for valid predicted points
            gt_mask: Optional (B, M) boolean mask for valid GT points

        Returns:
            Chamfer distance loss
        """
        # Handle masks by replacing invalid points with large values
        if pred_mask is not None:
            pred_points = pred_points.clone()
            pred_points[~pred_mask] = float('inf')

        if gt_mask is not None:
            gt_points = gt_points.clone()
            gt_points[~gt_mask] = float('inf')

        # Normalize if requested
        if self.normalize_points:
            pred_points = self._normalize(pred_points)
            gt_points = self._normalize(gt_points)

        # Compute Chamfer distance
        if self.loss_type == "l1":
            return chamfer_distance_l1(
                pred_points, gt_points,
                point_reduction=self.point_reduction,
                batch_reduction=self.batch_reduction,
                bidirectional=self.bidirectional,
            )
        else:  # l2
            return chamfer_distance(
                pred_points, gt_points,
                point_reduction=self.point_reduction,
                batch_reduction=self.batch_reduction,
                bidirectional=self.bidirectional,
            )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"loss_type={self.loss_type}, "
            f"point_reduction={self.point_reduction}, "
            f"batch_reduction={self.batch_reduction}, "
            f"bidirectional={self.bidirectional}, "
            f"normalize_points={self.normalize_points})"
        )

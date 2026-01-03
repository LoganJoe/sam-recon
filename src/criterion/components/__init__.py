"""
Loss function components for Multi-View Late Fusion training.

Components:
- ShapeLoss: MSE loss on shape tokens
- RotationLoss: Geodesic loss on SO(3) rotations
- TranslationScaleLoss: L1/L2 loss on translation and scale vectors
- ChamferDistanceLoss: Chamfer distance between point clouds
- VoxelIoULoss: IoU/Dice loss for voxel occupancy grids
"""

from .shape_loss import ShapeLoss
from .rotation_loss import RotationLoss, geodesic_loss, orthogonalize_6d
from .translation_scale_loss import TranslationScaleLoss
from .chamfer_loss import ChamferDistanceLoss, chamfer_distance, chamfer_distance_l1
from .iou_loss import (
    VoxelIoULoss,
    BinaryCrossEntropyVoxelLoss,
    voxel_iou,
    soft_voxel_iou,
    dice_coefficient,
)

__all__ = [
    # Shape losses
    "ShapeLoss",
    "ChamferDistanceLoss",
    "chamfer_distance",
    "chamfer_distance_l1",
    # Voxel losses
    "VoxelIoULoss",
    "BinaryCrossEntropyVoxelLoss",
    "voxel_iou",
    "soft_voxel_iou",
    "dice_coefficient",
    # Rotation losses
    "RotationLoss",
    "geodesic_loss",
    "orthogonalize_6d",
    # Translation/Scale losses
    "TranslationScaleLoss",
]

"""
Criterion implementations for Multi-View Late Fusion.

Main criteria:
- FusionLossLatent: Latent-space loss for shape tokens and pose parameters
- FusionLossVoxel: Voxel-space loss (IoU, Chamfer distance)
- SparseStructureVAELoss: VAE loss for sparse structure autoencoder
- LatentInversionLoss: Loss for encoder training via latent inversion

Component losses:
- ShapeLoss: MSE loss on shape tokens
- RotationLoss: Geodesic loss on SO(3) rotations
- TranslationScaleLoss: L1/L2 loss on translation and scale vectors
- VoxelIoULoss: IoU/Dice loss on voxel grids
- ChamferDistanceLoss: Chamfer distance on point clouds

Utilities:
- geodesic_loss: Functional interface for geodesic rotation loss
- orthogonalize_6d: Orthogonalize 6D rotation representation
"""

from .fusion_loss_latent import FusionLossLatent
from .fusion_loss_voxel import FusionLossVoxel
from .sparse_structure_vae_loss import SparseStructureVAELoss
from .components import (
    ShapeLoss,
    RotationLoss,
    TranslationScaleLoss,
    VoxelIoULoss,
    ChamferDistanceLoss,
    geodesic_loss,
    orthogonalize_6d,
)

__all__ = [
    "FusionLossLatent",
    "FusionLossVoxel",
    "SparseStructureVAELoss",
    "LatentInversionLoss",
    "ShapeLoss",
    "RotationLoss",
    "TranslationScaleLoss",
    "VoxelIoULoss",
    "ChamferDistanceLoss",
    "geodesic_loss",
    "orthogonalize_6d",
]

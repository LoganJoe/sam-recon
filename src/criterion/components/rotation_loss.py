"""
RotationLoss: Geodesic loss on SO(3) rotations.

Computes the geodesic distance between rotations on the SO(3) manifold,
which is the proper metric for comparing rotations.

Uses 6D continuous rotation representation (Zhou et al., CVPR 2019)
for continuity during optimization.

References:
- "On the Continuity of Rotation Representations in Neural Networks"
  Zhou et al., CVPR 2019: https://arxiv.org/abs/1812.07035
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Try to import pytorch3d, fallback to custom implementations
try:
    from pytorch3d.transforms import (
        rotation_6d_to_matrix,
        matrix_to_rotation_6d,
    )

    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False


def rotation_6d_to_matrix_custom(rot_6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to rotation matrices using Gram-Schmidt.

    Args:
        rot_6d: (*, 6) 6D rotation vectors (two column vectors concatenated)

    Returns:
        (*, 3, 3) rotation matrices
    """
    batch_shape = rot_6d.shape[:-1]
    rot_6d = rot_6d.reshape(-1, 6)

    a1 = rot_6d[:, :3]
    a2 = rot_6d[:, 3:]

    # Gram-Schmidt orthonormalization with eps to prevent NaN from zero vectors
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-6)
    b3 = torch.cross(b1, b2, dim=-1)

    R = torch.stack([b1, b2, b3], dim=-1)
    return R.reshape(*batch_shape, 3, 3)


def matrix_to_rotation_6d_custom(R: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrices to 6D rotation representation.

    Args:
        R: (*, 3, 3) rotation matrices

    Returns:
        (*, 6) 6D rotation vectors
    """
    batch_shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)

    # Take first two columns
    rot_6d = R[:, :, :2].transpose(-1, -2).reshape(-1, 6)
    return rot_6d.reshape(*batch_shape, 6)


def so3_relative_angle_custom(
    R1: torch.Tensor,
    R2: torch.Tensor,
    cos_angle: bool = False,
    cos_bound: float = 1e-3,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Compute the relative angle between two rotation matrices.

    The relative angle is the geodesic distance on SO(3).

    Args:
        R1: (*, 3, 3) first rotation matrices
        R2: (*, 3, 3) second rotation matrices
        cos_angle: If True, return cosine of angle instead of angle
        cos_bound: Clamp bound for numerical stability
        eps: Small epsilon for numerical stability

    Returns:
        (*,) relative angles in radians (or cosines if cos_angle=True)
    """
    batch_shape = R1.shape[:-2]
    R1 = R1.reshape(-1, 3, 3)
    R2 = R2.reshape(-1, 3, 3)

    # R_rel = R1^T @ R2
    R_rel = torch.bmm(R1.transpose(-1, -2), R2)

    # angle = arccos((trace(R_rel) - 1) / 2)
    trace = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
    cos_theta = (trace - 1.0) / 2.0

    # Clamp for numerical stability
    cos_theta = cos_theta.clamp(-1.0 + cos_bound, 1.0 - cos_bound)

    if cos_angle:
        return cos_theta.reshape(*batch_shape)

    theta = torch.acos(cos_theta)
    return theta.reshape(*batch_shape)


# Use pytorch3d if available, otherwise use custom implementations
# NOTE: Always use custom so3_relative_angle to avoid BFloat16 dtype issues
# in pytorch3d's acos_linear_extrapolation (RuntimeError: Index put requires
# the source and destination dtypes match)
if HAS_PYTORCH3D:
    _rotation_6d_to_matrix = rotation_6d_to_matrix
    _matrix_to_rotation_6d = matrix_to_rotation_6d
else:
    _rotation_6d_to_matrix = rotation_6d_to_matrix_custom
    _matrix_to_rotation_6d = matrix_to_rotation_6d_custom

# Always use custom implementation - pytorch3d's version has dtype issues with mixed precision
_so3_relative_angle = so3_relative_angle_custom


def geodesic_loss(
    pred_rot6d: torch.Tensor,
    gt_rot6d: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Geodesic loss on SO(3).

    Computes the geodesic distance (angle) between predicted and ground truth
    rotations on the SO(3) manifold.

    Args:
        pred_rot6d: (*, 6) predicted 6D rotation representation
        gt_rot6d: (*, 6) ground truth 6D rotation representation
        reduction: Reduction method ('mean', 'sum', 'none')

    Returns:
        Geodesic distance in radians
    """
    # Cast to float32 before all operations to avoid BFloat16 compatibility issues
    # with pytorch3d's acos_linear_extrapolation which requires matching dtypes
    pred_rot6d_f32 = pred_rot6d.float()
    gt_rot6d_f32 = gt_rot6d.float()

    pred_mat = _rotation_6d_to_matrix(pred_rot6d_f32)
    gt_mat = _rotation_6d_to_matrix(gt_rot6d_f32)

    angles = _so3_relative_angle(pred_mat, gt_mat)

    if reduction == "none":
        return angles
    elif reduction == "sum":
        return angles.sum()
    else:  # mean
        return angles.mean()


def orthogonalize_6d(rot6d: torch.Tensor) -> torch.Tensor:
    """
    Orthogonalize 6D rotation representation using Gram-Schmidt.

    Ensures the 6D representation corresponds to a valid rotation matrix.

    Args:
        rot6d: (*, 6) 6D rotation vectors

    Returns:
        (*, 6) orthogonalized 6D rotation vectors
    """
    # Cast to float32 for numerical stability, then back to original dtype
    original_dtype = rot6d.dtype
    mat = _rotation_6d_to_matrix(rot6d.float())
    result = _matrix_to_rotation_6d(mat)
    return result.to(original_dtype)


class RotationLoss(nn.Module):
    """
    Rotation loss for 6D continuous rotation representation.

    Supports multiple loss types:
    - 'geodesic': Geodesic distance on SO(3) (default, recommended)
    - 'mse': MSE on 6D representation (simpler but less geometrically meaningful)
    - 'chordal': Frobenius norm on rotation matrices

    The geodesic loss is the proper metric on SO(3) and should be preferred
    for rotation regression tasks.

    Args:
        loss_type: Type of rotation loss ('geodesic', 'mse', 'chordal')
        reduction: Reduction method ('mean', 'sum', 'none')
        normalize_angle: If True, divide geodesic angle by pi to normalize to [0, 1]
    """

    def __init__(
        self,
        loss_type: str = "geodesic",
        reduction: str = "mean",
        normalize_angle: bool = False,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.reduction = reduction
        self.normalize_angle = normalize_angle

        if loss_type not in ("geodesic", "mse", "chordal"):
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def forward(
        self,
        pred_rot: torch.Tensor,
        gt_rot: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute rotation loss.

        Args:
            pred_rot: (*, 6) predicted 6D rotation
            gt_rot: (*, 6) ground truth 6D rotation
            mask: Optional (*,) boolean mask for valid samples

        Returns:
            Scalar rotation loss
        """
        if self.loss_type == "mse":
            loss = F.mse_loss(pred_rot, gt_rot, reduction="none")
            loss = loss.sum(dim=-1)  # Sum over 6D dimension
        elif self.loss_type == "chordal":
            # Chordal distance: ||R1 - R2||_F
            # Cast to float32 for numerical stability
            pred_mat = _rotation_6d_to_matrix(pred_rot.float())
            gt_mat = _rotation_6d_to_matrix(gt_rot.float())
            diff = pred_mat - gt_mat
            loss = (diff * diff).sum(dim=(-2, -1))  # Squared Frobenius norm
        else:  # geodesic
            loss = geodesic_loss(pred_rot, gt_rot, reduction="none")
            if self.normalize_angle:
                loss = loss / torch.pi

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

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"loss_type={self.loss_type}, "
            f"reduction={self.reduction}, "
            f"normalize_angle={self.normalize_angle})"
        )

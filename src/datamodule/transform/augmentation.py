"""
Augmentation transforms for multi-view fusion training.

Transforms are applied to the sample dictionary and modify:
- shape_tokens: (V, N, 8) per-view shape tokens
- layout_tokens: (V, 13) per-view layout tokens (6D rot + 3 trans + 3 scale + 1 trans_scale)
- camera_poses: (V, 4, 4) camera-to-world matrices
- gt_*: Ground truth values

All transforms are designed to be geometrically consistent across views.
"""

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# Try to import pytorch3d, fallback to custom implementations
try:
    from pytorch3d.transforms import (
        axis_angle_to_matrix,
        matrix_to_rotation_6d,
        rotation_6d_to_matrix,
    )
except ImportError:
    # Custom implementations when pytorch3d is not available

    def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
        """
        Convert axis-angle representation to rotation matrices.

        Args:
            axis_angle: (*, 3) axis-angle vectors

        Returns:
            (*, 3, 3) rotation matrices
        """
        batch_shape = axis_angle.shape[:-1]
        axis_angle = axis_angle.reshape(-1, 3)

        angle = torch.norm(axis_angle, dim=-1, keepdim=True)
        axis = axis_angle / (angle + 1e-8)

        # Rodrigues' formula
        K = torch.zeros(axis_angle.shape[0], 3, 3, device=axis_angle.device, dtype=axis_angle.dtype)
        K[:, 0, 1] = -axis[:, 2]
        K[:, 0, 2] = axis[:, 1]
        K[:, 1, 0] = axis[:, 2]
        K[:, 1, 2] = -axis[:, 0]
        K[:, 2, 0] = -axis[:, 1]
        K[:, 2, 1] = axis[:, 0]

        angle = angle.unsqueeze(-1)
        I = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).unsqueeze(0)
        R = I + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)

        return R.reshape(*batch_shape, 3, 3)

    def rotation_6d_to_matrix(rot_6d: torch.Tensor) -> torch.Tensor:
        """
        Convert 6D rotation representation to rotation matrices.

        Args:
            rot_6d: (*, 6) 6D rotation vectors (two column vectors)

        Returns:
            (*, 3, 3) rotation matrices
        """
        batch_shape = rot_6d.shape[:-1]
        rot_6d = rot_6d.reshape(-1, 6)

        a1 = rot_6d[:, :3]
        a2 = rot_6d[:, 3:]

        # Gram-Schmidt orthonormalization
        b1 = a1 / (torch.norm(a1, dim=-1, keepdim=True) + 1e-8)
        b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
        b2 = b2 / (torch.norm(b2, dim=-1, keepdim=True) + 1e-8)
        b3 = torch.cross(b1, b2, dim=-1)

        R = torch.stack([b1, b2, b3], dim=-1)
        return R.reshape(*batch_shape, 3, 3)

    def matrix_to_rotation_6d(R: torch.Tensor) -> torch.Tensor:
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
        rot_6d = R[:, :, :2].reshape(-1, 6)
        return rot_6d.reshape(*batch_shape, 6)


class ViewDropout(nn.Module):
    """
    Randomly drop views during training.

    Drops views with probability `dropout_prob`, ensuring at least `min_views` remain.
    Dropped views are removed from the sample, reducing the view dimension.
    """

    def __init__(self, dropout_prob: float = 0.15, min_views: int = 2):
        """
        Args:
            dropout_prob: Probability of dropping each view
            min_views: Minimum number of views to keep
        """
        super().__init__()
        self.dropout_prob = dropout_prob
        self.min_views = min_views

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply view dropout to sample."""
        shape_tokens = sample["shape_tokens"]
        num_views = shape_tokens.shape[0]

        if num_views <= self.min_views:
            return sample

        # Determine which views to keep
        keep_mask = torch.rand(num_views) > self.dropout_prob

        # Ensure minimum views
        if keep_mask.sum() < self.min_views:
            # Randomly select min_views to keep
            indices = torch.randperm(num_views)[: self.min_views]
            keep_mask = torch.zeros(num_views, dtype=torch.bool)
            keep_mask[indices] = True

        # Apply mask to view-dependent tensors
        sample["shape_tokens"] = sample["shape_tokens"][keep_mask]
        sample["layout_tokens"] = sample["layout_tokens"][keep_mask]
        sample["camera_poses"] = sample["camera_poses"][keep_mask]

        if "view_indices" in sample:
            sample["view_indices"] = sample["view_indices"][keep_mask]

        return sample


class WorldRotation(nn.Module):
    """
    Apply random world rotation to all views consistently.

    Rotates the entire scene in world coordinates, which requires:
    1. Transforming camera poses
    2. Transforming layout rotations
    3. Transforming layout translations
    4. Shape tokens remain unchanged (they're in canonical object space)
    """

    def __init__(self, rotation_range: float = 180.0):
        """
        Args:
            rotation_range: Maximum rotation angle in degrees (for each axis)
        """
        super().__init__()
        self.rotation_range = math.radians(rotation_range)

    def _random_rotation_matrix(self, device: torch.device = None, dtype: torch.dtype = None) -> torch.Tensor:
        """Generate a random rotation matrix."""
        # Random axis-angle rotation
        axis = torch.randn(3, device=device, dtype=dtype)
        axis = axis / axis.norm()
        angle = random.uniform(-self.rotation_range, self.rotation_range)
        axis_angle = axis * angle
        return axis_angle_to_matrix(axis_angle.unsqueeze(0)).squeeze(0)

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply world rotation to sample."""
        camera_poses = sample["camera_poses"]  # (V, 4, 4)
        device = camera_poses.device
        dtype = camera_poses.dtype

        R_world = self._random_rotation_matrix(device=device, dtype=dtype)  # (3, 3)
        V = camera_poses.shape[0]

        # Build 4x4 world rotation matrix
        R_world_4x4 = torch.eye(4, device=device, dtype=dtype)
        R_world_4x4[:3, :3] = R_world

        # Apply to each camera pose
        new_camera_poses = R_world_4x4.unsqueeze(0) @ camera_poses
        sample["camera_poses"] = new_camera_poses

        # Transform layout rotations: R_new = R_world @ R_obj
        layout_tokens = sample["layout_tokens"]  # (V, 13)
        rot_6d = layout_tokens[:, :6]  # (V, 6)
        R_obj = rotation_6d_to_matrix(rot_6d)  # (V, 3, 3)
        R_new = R_world.unsqueeze(0) @ R_obj  # (V, 3, 3)
        rot_6d_new = matrix_to_rotation_6d(R_new)  # (V, 6)

        # Transform layout translations: t_new = R_world @ t
        trans = layout_tokens[:, 6:9]  # (V, 3)
        trans_new = (R_world @ trans.T).T  # (V, 3)

        # Reconstruct layout tokens
        scale = layout_tokens[:, 9:12]  # (V, 3) - unchanged
        trans_scale = layout_tokens[:, 12:13]  # (V, 1) - unchanged
        sample["layout_tokens"] = torch.cat([rot_6d_new, trans_new, scale, trans_scale], dim=-1)

        # Transform ground truth
        if "gt_rotation" in sample:
            gt_rot = sample["gt_rotation"]  # (6,)
            gt_R = rotation_6d_to_matrix(gt_rot.unsqueeze(0)).squeeze(0)  # (3, 3)
            gt_R_new = R_world @ gt_R
            sample["gt_rotation"] = matrix_to_rotation_6d(gt_R_new.unsqueeze(0)).squeeze(0)

        if "gt_translation" in sample:
            gt_trans = sample["gt_translation"]  # (3,)
            sample["gt_translation"] = R_world @ gt_trans

        return sample


class WorldTranslation(nn.Module):
    """
    Apply random world translation to all views consistently.

    Translates the entire scene in world coordinates.
    """

    def __init__(self, translation_range: float = 0.3):
        """
        Args:
            translation_range: Maximum translation magnitude
        """
        super().__init__()
        self.translation_range = translation_range

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply world translation to sample."""
        camera_poses = sample["camera_poses"]  # (V, 4, 4)
        device = camera_poses.device
        dtype = camera_poses.dtype

        # Random translation vector
        t_world = torch.randn(3, device=device, dtype=dtype) * self.translation_range

        # Transform camera poses: add translation to camera position
        camera_poses = camera_poses.clone()
        camera_poses[:, :3, 3] = camera_poses[:, :3, 3] + t_world
        sample["camera_poses"] = camera_poses

        # Transform layout translations
        layout_tokens = sample["layout_tokens"]  # (V, 13)
        layout_tokens = layout_tokens.clone()
        layout_tokens[:, 6:9] = layout_tokens[:, 6:9] + t_world
        sample["layout_tokens"] = layout_tokens

        # Transform ground truth translation
        if "gt_translation" in sample:
            sample["gt_translation"] = sample["gt_translation"] + t_world

        return sample


class CameraNoise(nn.Module):
    """
    Add noise to camera poses (simulating camera calibration errors).

    Adds small perturbations to camera rotation and translation.
    """

    def __init__(
        self,
        rotation_range: float = 5.0,  # degrees
        translation_range: float = 0.05,
    ):
        """
        Args:
            rotation_range: Maximum rotation noise in degrees
            translation_range: Maximum translation noise magnitude
        """
        super().__init__()
        self.rotation_range = math.radians(rotation_range)
        self.translation_range = translation_range

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Add noise to camera poses."""
        camera_poses = sample["camera_poses"].clone()  # (V, 4, 4)
        device = camera_poses.device
        dtype = camera_poses.dtype
        V = camera_poses.shape[0]

        for i in range(V):
            # Add rotation noise
            axis = torch.randn(3, device=device, dtype=dtype)
            axis = axis / axis.norm()
            angle = random.uniform(-self.rotation_range, self.rotation_range)
            axis_angle = axis * angle
            R_noise = axis_angle_to_matrix(axis_angle.unsqueeze(0)).squeeze(0)

            camera_poses[i, :3, :3] = R_noise @ camera_poses[i, :3, :3]

            # Add translation noise
            t_noise = torch.randn(3, device=device, dtype=dtype) * self.translation_range
            camera_poses[i, :3, 3] = camera_poses[i, :3, 3] + t_noise

        sample["camera_poses"] = camera_poses
        return sample


class TokenNoise(nn.Module):
    """
    Add Gaussian noise to shape tokens.

    Simulates noise in the SAM3D stage 1 predictions.
    """

    def __init__(self, noise_std: float = 0.005):
        """
        Args:
            noise_std: Standard deviation of Gaussian noise
        """
        super().__init__()
        self.noise_std = noise_std

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Add noise to shape tokens."""
        shape_tokens = sample["shape_tokens"]  # (V, N, 8)
        noise = torch.randn_like(shape_tokens) * self.noise_std
        sample["shape_tokens"] = shape_tokens + noise
        return sample


class ScaleJitter(nn.Module):
    """
    Apply random scale jitter to the scene.

    Scales the entire scene uniformly, affecting translations and scales.
    """

    def __init__(self, jitter_range: float = 0.15):
        """
        Args:
            jitter_range: Maximum scale jitter (e.g., 0.15 means scale varies from 0.85 to 1.15)
        """
        super().__init__()
        self.jitter_range = jitter_range

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply scale jitter to sample."""
        camera_poses = sample["camera_poses"]  # (V, 4, 4)
        dtype = camera_poses.dtype

        # Random uniform scale factor (keep as Python float for simplicity)
        scale_factor = 1.0 + random.uniform(-self.jitter_range, self.jitter_range)

        # Scale camera translations
        camera_poses = camera_poses.clone()
        camera_poses[:, :3, 3] = camera_poses[:, :3, 3] * scale_factor
        sample["camera_poses"] = camera_poses

        # Scale layout translations and scales
        layout_tokens = sample["layout_tokens"].clone()  # (V, 13)
        layout_tokens[:, 6:9] = layout_tokens[:, 6:9] * scale_factor  # translation
        layout_tokens[:, 9:12] = layout_tokens[:, 9:12] * scale_factor  # scale
        sample["layout_tokens"] = layout_tokens

        # Scale ground truth
        if "gt_translation" in sample:
            sample["gt_translation"] = sample["gt_translation"] * scale_factor
        if "gt_scale" in sample:
            sample["gt_scale"] = sample["gt_scale"] * scale_factor

        return sample


class MultiViewAugmentation(nn.Module):
    """
    Composed augmentation pipeline for multi-view fusion training.

    Applies multiple augmentations in sequence based on configuration.
    """

    def __init__(
        self,
        enabled: bool = True,
        view_dropout_prob: float = 0.15,
        min_views: int = 2,
        world_rotation_range: float = 180.0,
        world_translation_range: float = 0.3,
        camera_rotation_range: float = 5.0,
        camera_translation_range: float = 0.05,
        token_noise_std: float = 0.005,
        scale_jitter_range: float = 0.15,
    ):
        """
        Args:
            enabled: Whether to apply augmentations
            view_dropout_prob: Probability of dropping each view
            min_views: Minimum number of views to keep
            world_rotation_range: Maximum world rotation in degrees
            world_translation_range: Maximum world translation magnitude
            camera_rotation_range: Maximum camera noise rotation in degrees
            camera_translation_range: Maximum camera noise translation magnitude
            token_noise_std: Standard deviation of shape token noise
            scale_jitter_range: Maximum scale jitter factor
        """
        super().__init__()
        self.enabled = enabled

        if enabled:
            self.transforms = nn.ModuleList(
                [
                    ViewDropout(dropout_prob=view_dropout_prob, min_views=min_views),
                    WorldRotation(rotation_range=world_rotation_range),
                    WorldTranslation(translation_range=world_translation_range),
                    ScaleJitter(jitter_range=scale_jitter_range),
                    CameraNoise(
                        rotation_range=camera_rotation_range,
                        translation_range=camera_translation_range,
                    ),
                    TokenNoise(noise_std=token_noise_std),
                ]
            )
        else:
            self.transforms = nn.ModuleList([])

    def forward(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Apply all augmentations to sample."""
        if not self.enabled:
            return sample

        for transform in self.transforms:
            sample = transform(sample)

        return sample

    @classmethod
    def from_config(cls, cfg) -> "MultiViewAugmentation":
        """Create augmentation from config."""
        aug_cfg = cfg.AUGMENTATION
        dm_cfg = cfg.DATAMODULE

        return cls(
            enabled=aug_cfg.ENABLED,
            view_dropout_prob=aug_cfg.VIEW_DROPOUT_PROB,
            min_views=aug_cfg.MIN_VIEWS,
            world_rotation_range=aug_cfg.WORLD_ROTATION_RANGE,
            world_translation_range=aug_cfg.WORLD_TRANSLATION_RANGE,
            camera_rotation_range=aug_cfg.CAMERA_ROTATION_RANGE,
            camera_translation_range=aug_cfg.CAMERA_TRANSLATION_RANGE,
            token_noise_std=aug_cfg.TOKEN_NOISE_STD,
            scale_jitter_range=aug_cfg.WORLD_SCALE_JITTER,
        )

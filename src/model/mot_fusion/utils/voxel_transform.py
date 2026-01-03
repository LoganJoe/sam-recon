"""Utilities for transforming voxel grids with rotation, translation, scale."""

from typing import Tuple

import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(rot_6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to 3x3 rotation matrix.

    Uses Gram-Schmidt orthonormalization to ensure valid rotation matrix.

    Args:
        rot_6d: (..., 6) 6D rotation (two column vectors concatenated)

    Returns:
        (..., 3, 3) rotation matrix
    """
    # Extract two column vectors
    a1 = rot_6d[..., :3]
    a2 = rot_6d[..., 3:6]

    # Gram-Schmidt orthonormalization
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    # Stack as column vectors to form rotation matrix
    return torch.stack([b1, b2, b3], dim=-1)


def create_voxel_coords(
    resolution: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create normalized voxel coordinate grid.

    Creates a grid of voxel center coordinates in the range [-0.5, 0.5].

    Args:
        resolution: voxel grid resolution (R)
        device: target device
        dtype: target dtype

    Returns:
        (R^3, 3) coordinate grid with values in [-0.5, 0.5]
    """
    # Create 1D coordinate array
    coords_1d = torch.arange(resolution, device=device, dtype=dtype)

    # Create 3D meshgrid
    coords = torch.stack(
        torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing='ij'),
        dim=-1
    )  # (R, R, R, 3)

    # Normalize to [-0.5, 0.5] (voxel centers)
    # voxel center at index i is at position (i + 0.5) / R - 0.5
    coords = (coords + 0.5) / resolution - 0.5

    return coords.reshape(-1, 3)  # (R^3, 3)


def apply_rts_to_voxel_grid(
    voxel: torch.Tensor,
    rotation_6d: torch.Tensor,
    translation: torch.Tensor,
    scale: torch.Tensor,
    output_resolution: int = 64,
) -> torch.Tensor:
    """
    Apply rotation, translation, scale to voxel grid.

    Uses inverse transform with grid_sample for differentiable transformation.
    For each output voxel position, computes where it came from in the input
    voxel grid, then samples using trilinear interpolation.

    Transform order (forward): scale -> rotate -> translate
    x_out = R @ (s * x_in) + t

    Args:
        voxel: (B, 1, R, R, R) input voxel grid
        rotation_6d: (B, 6) 6D rotation representation
        translation: (B, 3) translation vector
        scale: (B, 3) scale factors
        output_resolution: output grid resolution

    Returns:
        (B, 1, R_out, R_out, R_out) transformed voxel grid
    """
    B = voxel.shape[0]
    R_out = output_resolution
    device = voxel.device
    dtype = voxel.dtype

    # Convert 6D rotation to matrix
    R_mat = rotation_6d_to_matrix(rotation_6d)  # (B, 3, 3)

    # Inverse rotation is transpose for orthogonal matrix
    R_inv = R_mat.transpose(-1, -2)  # (B, 3, 3)

    # Create output coordinate grid
    out_coords = create_voxel_coords(R_out, device, dtype)  # (R_out^3, 3)
    out_coords = out_coords.unsqueeze(0).expand(B, -1, -1)  # (B, R_out^3, 3)

    # Inverse transform: output_coord -> input_coord
    # Forward: x_out = R @ (s * x_in) + t
    # Inverse: x_in = (R^T @ (x_out - t)) / s

    # Step 1: Subtract translation
    coords = out_coords - translation.unsqueeze(1)  # (B, R_out^3, 3)

    # Step 2: Apply inverse rotation
    # coords @ R_inv.T is equivalent to (R_inv @ coords.T).T
    coords = torch.bmm(coords, R_inv.transpose(-1, -2))  # (B, R_out^3, 3)

    # Step 3: Apply inverse scale
    scale_inv = 1.0 / (scale.abs() + 1e-8)
    coords = coords * scale_inv.unsqueeze(1)  # (B, R_out^3, 3)

    # Normalize to [-1, 1] for grid_sample
    # Input voxel coords are in [-0.5, 0.5], so multiply by 2
    coords = coords * 2.0

    # Reshape for grid_sample: (B, D, H, W, 3)
    coords = coords.view(B, R_out, R_out, R_out, 3)

    # Flip order for grid_sample (expects x, y, z but we have z, y, x from meshgrid)
    # Actually grid_sample expects (x, y, z) in the last dim corresponding to (W, H, D)
    # Our meshgrid with indexing='ij' gives (D, H, W) ordering
    # So we need to flip: coords[..., [2, 1, 0]] to get (W, H, D) = (x, y, z)
    coords = coords[..., [2, 1, 0]]

    # Sample from input voxel
    # grid_sample expects (B, C, D, H, W) and grid (B, D, H, W, 3)
    output = F.grid_sample(
        voxel,
        coords,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True,
    )

    return output


def voxel_to_points(
    voxel: torch.Tensor,
    threshold: float = 0.5,
    normalize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract point cloud from voxel grid.

    Extracts the centers of occupied voxels as a point cloud.

    Args:
        voxel: (B, 1, R, R, R) voxel occupancy grid
        threshold: occupancy threshold for determining occupied voxels
        normalize: whether to normalize coords to [-0.5, 0.5]

    Returns:
        coords: (N_total, 4) coordinates as [batch_idx, x, y, z]
        weights: (N_total,) occupancy values at each point
    """
    B = voxel.shape[0]
    R = voxel.shape[-1]

    # Threshold to get occupied mask
    occupied = voxel.squeeze(1) > threshold  # (B, R, R, R)

    # Get coordinates of occupied voxels
    coords = torch.nonzero(occupied)  # (N, 4) with [b, z, y, x] due to meshgrid ordering
    weights = voxel.squeeze(1)[occupied]  # (N,)

    if normalize:
        # Normalize spatial coords to [-0.5, 0.5]
        coords_float = coords.float()
        # coords[:, 1:] contains spatial indices, normalize them
        coords_float[:, 1:] = (coords_float[:, 1:] + 0.5) / R - 0.5
        return coords_float, weights

    return coords.float(), weights


def voxel_to_points_batched(
    voxel: torch.Tensor,
    num_points: int,
    threshold: float = 0.5,
) -> torch.Tensor:
    """
    Extract fixed-size point cloud from voxel grid for each batch.

    Samples or pads points to ensure consistent size across batches.

    Args:
        voxel: (B, 1, R, R, R) voxel occupancy grid
        num_points: number of points to extract per batch
        threshold: occupancy threshold

    Returns:
        (B, num_points, 3) point cloud with coords in [-0.5, 0.5]
    """
    B = voxel.shape[0]
    R = voxel.shape[-1]
    device = voxel.device
    dtype = voxel.dtype

    # Threshold to get occupied mask
    occupied = voxel.squeeze(1) > threshold  # (B, R, R, R)

    points_list = []
    for b in range(B):
        # Get coordinates of occupied voxels for this batch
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

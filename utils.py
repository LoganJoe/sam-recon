from typing import Optional
import torch
import torch.nn.functional as F
from PIL import Image
from io import BytesIO
import base64
import numpy as np
import cv2
import matplotlib.pyplot as plt
from collections import namedtuple
import math
import torch

from pytorch3d.transforms import (
    Transform3d,
    quaternion_to_matrix,
    axis_angle_to_quaternion,
    axis_angle_to_matrix
)

DecomposedTransform = namedtuple(
    "DecomposedTransform", ["scale", "rotation", "translation"]
)

def umeyama(A: torch.Tensor, B: torch.Tensor, with_scale: bool = True) -> Transform3d:
    # implementation of umeyama algorithm
    # compute the rotation, scale, and translation that best aligns B to A
    assert A.shape == B.shape
    n, m = A.shape

    EA = A.mean(dim=0)
    EB = B.mean(dim=0)
    Ac = A - EA
    Bc = B - EB

    H = (Ac.T @ Bc) / n
    U, D, Vt = torch.linalg.svd(H)

    # reflection handling
    S = torch.eye(m, device=A.device, dtype=A.dtype)
    if torch.linalg.det(U @ Vt) < 0:
        S[-1, -1] = -1

    R = U @ S @ Vt

    if with_scale:
        VarB = torch.mean(torch.sum(Bc**2, dim=1))
        s = (D * torch.diag(S)).sum() / VarB
    else:
        s = torch.tensor(1.0, device=A.device, dtype=A.dtype)

    t = EA - s * (R @ EB)

    return compose_transform(scale=s[None,...], rotation=R.T[None,...], translation=t[None,...])


def compose_transform(
    scale: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor
) -> Transform3d:
    """
    Args:
        scale: (..., 3) or (..., ) or scalar tensor of scale factors
        rotation: (..., 3, 3) tensor of rotation matrices
        translation: (..., 3) tensor of translation vectors
    """
    if scale.ndim == 1:
        scale = scale.expand(rotation.shape[0], 3) # (..., 3)
    tfm = Transform3d(dtype=rotation.dtype, device=rotation.device)
    return tfm.scale(scale).rotate(rotation).translate(translation)


def decompose_transform(transform: Transform3d) -> DecomposedTransform:
    """
    Returns:
        scale: (..., 3) tensor of scale factors
        rotation: (..., 3, 3) tensor of rotation matrices
        translation: (..., 3) tensor of translation vectors
    """
    matrices = transform.get_matrix()
    scale = torch.norm(matrices[:, :3, :3], dim=-1)
    rotation = matrices[:, :3, :3] / scale.unsqueeze(-1)  # Normalize rotation matrix
    translation = matrices[:, 3, :3]  # Extract translation vector
    return DecomposedTransform(scale, rotation, translation)



def transform_voxels_to_world(
    camera_transform_matrix: torch.Tensor,  # (4, 4) c2w matrix for this camera
    rotation: torch.Tensor,                 # (4,) or (1,4) SAM-3D Objects quaternion [x, y, z, w]
    translation: torch.Tensor,              # (3,) or (1,3) object translation in camera world coords
    scale: torch.Tensor,                    # (1,) or (3,) or (1,3), object scale
    voxels: torch.Tensor,                   # (..., 3) voxel coordinates, in range [-0.5, 0.5]^3
) -> torch.Tensor:
    """
    Return: Voxels in unified world coordinates

    SAM-3D Objects provides transformation from unit voxel to camera-specific world:
    - rotation: object rotation in camera's world coordinate system
    - translation: object center in camera's world coordinate system
    - scale: object scale
    - voxels: normalized voxel coords in object's local frame [-0.5, 0.5]^3

    camera_transform_matrix (c2w) transforms from this camera's coordinate system to unified world.

    Transform chain:
    1. voxel (normalized) -> scaled voxel: apply scale
    2. scaled voxel -> camera world: apply rotation + translation (from SAM-3D)
    3. camera world -> unified world: apply c2w
    """

    device = rotation.device
    dtype = rotation.dtype

    cam_tf = camera_transform_matrix.to(device=device, dtype=dtype)
    rot_q = rotation.to(device=device, dtype=dtype)  # (4,)
    t_obj = translation.to(device=device, dtype=dtype)  # (3,)
    s = scale.to(device=device, dtype=dtype)  # (S,)

    voxels = voxels.to(device=device, dtype=dtype)

    R_c2w = cam_tf[:3, :3]
    t_c2w = cam_tf[:3, 3]
    

    ## ?

    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w

    R_obj = quaternion_to_matrix(rot_q)
    transform = compose_transform(scale=s, rotation=R_obj, translation=t_obj)
    x_cam_world = transform.transform_points(voxels.reshape(-1, 3))  # (N, 3)

    # Transform to unified world (camera world -> unified world)
    # x_unified = x_cam_world @ R_c2w.T + t_c2w  # (N, 3)
    x_unified = x_cam_world @ R_w2c.T + t_w2c  # (N, 3)

    return x_unified

def decode_base64_image(image_str: str) -> Image.Image:
    if "," in image_str:
        image_str = image_str.split(",")[1]

    image_bytes = base64.b64decode(image_str)
    image = Image.open(BytesIO(image_bytes))

    return image

def project_world_to_image(
    world_pts: torch.Tensor,                # (N, 3) in NeRF world
    camera_transform_matrix: torch.Tensor,  # (4, 4) c2w (OpenGL/NeRF)
    fl_x: float, fl_y: float,
    cx: float, cy: float,
    w: int, h: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = world_pts.device
    dtype = world_pts.dtype

    c2w = camera_transform_matrix.to(device=device, dtype=dtype).squeeze(0)
    w2c = torch.inverse(c2w)

    R_w2c = w2c[:3, :3]
    t_w2c = w2c[:3, 3]

    # world -> camera (row-vector form)
    pts_cam = world_pts @ R_w2c.T + t_w2c

    depth = -pts_cam[:, 2]
    valid_depth = depth > 0

    x_img = fl_x * (pts_cam[:, 0] / (depth + 1e-8)) + cx
    y_img = fl_y * (-pts_cam[:, 1] / (depth + 1e-8)) + cy  

    image_pts = torch.stack([x_img, y_img], dim=-1)
    w = int(w); h = int(h)
    valid_mask = (
        valid_depth
        & (x_img >= 0) & (x_img < w)
        & (y_img >= 0) & (y_img < h)
    )

    return image_pts, valid_mask

    
# def project_world_to_image(
#     world_pts: torch.Tensor,                    # (N, 3) points in world coordinates
#     camera_transform_matrix: torch.Tensor,      # (4, 4) w2c transform matrix
#     fl_x: float,                                # focal length x
#     fl_y: float,                                # focal length y
#     cx: float,                                  # principal point x
#     cy: float,                                  # principal point y
#     w: int,                                     # image width
#     h: int,                                     # image height
# ) -> tuple[torch.Tensor, torch.Tensor]:
#     """
#     Project 3D world points to 2D image coordinates.

#     Args:
#         world_pts: (N, 3) points in world coordinates
#         camera_transform_matrix: (4, 4) world-to-camera transform
#         fl_x, fl_y: focal lengths
#         cx, cy: principal point (image center)
#         w, h: image dimensions

#     Returns:
#         image_pts: (N, 2) pixel coordinates [x, y]
#         valid_mask: (N,) boolean mask for points in front of camera and inside image
#     """
#     device = world_pts.device
#     dtype = world_pts.dtype

#     cam_tf = camera_transform_matrix.to(device=device, dtype=dtype).squeeze(0)
#     print(cam_tf.shape)
#     # Transform world points to camera coordinates
#     R_w2c = cam_tf[:3, :3]
#     t_w2c = cam_tf[:3, 3]
#     print(R_w2c.shape, t_w2c.shape)
#     # pts_cam = R_w2c @ pts_world + t_w2c
#     pts_cam = world_pts @ R_w2c.T + t_w2c  # (N, 3)
#     print(pts_cam.shape)
#     # Check which points are in front of camera (z > 0)
#     depth = pts_cam[:, 2]
#     valid_depth = depth > 0

#     # Project to image plane using pinhole camera model
#     # x_img = fl_x * (x_cam / z_cam) + cx
#     # y_img = fl_y * (y_cam / z_cam) + cy
#     x_img = w - (fl_x * (pts_cam[:, 0] / (depth + 1e-8)) + cx)
#     y_img = h - (fl_y * (pts_cam[:, 1] / (depth + 1e-8)) + cy)
#     image_pts = torch.stack([x_img, y_img], dim=-1)  # (N, 2)

#     # Check which points are inside the image bounds
#     valid_x = (x_img >= 0) & (x_img < w)
#     valid_y = (y_img >= 0) & (y_img < h)
#     valid_mask = valid_depth & valid_x & valid_y

#     return image_pts, valid_mask


def overlay_points_on_image(
    image: Image.Image,
    points_2d: torch.Tensor,      # (N, 2) pixel coordinates
    valid_mask: torch.Tensor,     # (N,) boolean mask
    color: tuple = (255, 0, 0),   # RGB color
    radius: int = 2,
) -> Image.Image:
    """
    Overlay 2D points on an image.

    Args:
        image: PIL Image
        points_2d: (N, 2) pixel coordinates [x, y]
        valid_mask: (N,) boolean mask for valid points
        color: RGB color tuple
        radius: point radius in pixels

    Returns:
        image_with_overlay: PIL Image with points overlaid
    """
    import cv2

    # Convert PIL to numpy
    img_np = np.array(image)

    # Get valid points
    valid_pts = points_2d[valid_mask].cpu().numpy()

    # Draw circles on image
    for pt in valid_pts:
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(img_np, (x, y), radius, color, -1)

    # Convert back to PIL
    return Image.fromarray(img_np)


def export_pointcloud_to_ply(
    points: np.ndarray,           # (N, 3) point coordinates
    filepath: str,                # Output .ply file path
    colors: Optional[np.ndarray] = None,    # Optional (N, 3) RGB colors in [0, 255]
    normals: Optional[np.ndarray] = None,   # Optional (N, 3) normal vectors
):
    """
    Export a point cloud to PLY format.

    Args:
        points: (N, 3) numpy array of point coordinates [x, y, z]
        filepath: Path to save the .ply file
        colors: Optional (N, 3) numpy array of RGB colors in range [0, 255]
        normals: Optional (N, 3) numpy array of normal vectors

    Example:
        points = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]])
        export_pointcloud_to_ply(points, "output.ply", colors=colors)
    """
    # Convert torch tensors to numpy if needed
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if colors is not None and isinstance(colors, torch.Tensor):
        colors = colors.cpu().numpy()
    if normals is not None and isinstance(normals, torch.Tensor):
        normals = normals.cpu().numpy()

    N = len(points)
    assert points.shape == (N, 3), f"points must be (N, 3), got {points.shape}"

    # Validate colors
    has_color = colors is not None
    if has_color:
        assert colors.shape == (N, 3), f"colors must be (N, 3), got {colors.shape}"
        colors = colors.astype(np.uint8)

    # Validate normals
    has_normal = normals is not None
    if has_normal:
        assert normals.shape == (N, 3), f"normals must be (N, 3), got {normals.shape}"

    # Write PLY file
    with open(filepath, 'w') as f:
        # Write header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")

        if has_normal:
            f.write("property float nx\n")
            f.write("property float ny\n")
            f.write("property float nz\n")

        if has_color:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")

        f.write("end_header\n")

        # Write vertex data
        for i in range(N):
            x, y, z = points[i]
            line = f"{x} {y} {z}"

            if has_normal:
                nx, ny, nz = normals[i]
                line += f" {nx} {ny} {nz}"

            if has_color:
                r, g, b = colors[i]
                line += f" {r} {g} {b}"

            f.write(line + "\n")

    print(f"Exported {N} points to {filepath}")


def generate_normalized_pointcloud_npz(
    points: np.ndarray,           # (N, 3) point coordinates
    filepath: str,                # Output .npz file path
):
    """
    Generate an npz file containing normalized point cloud data.

    Args:
        points: (N, 3) numpy array of point coordinates [x, y, z]
        filepath: Path to save the .npz file

    The npz file will contain:
        - points: (N, 3) point cloud normalized to [-1, 1] range
        - normals: (N, 3) normals set to [0, 0, 0]

    Example:
        points = np.random.rand(1000, 3) * 10  # Random points in [0, 10]
        generate_normalized_pointcloud_npz(points, "output.npz")
    """
    # Convert torch tensors to numpy if needed
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()

    N = len(points)
    assert points.shape == (N, 3), f"points must be (N, 3), got {points.shape}"

    # Normalize points to [-1, 1] range
    # Find the bounding box
    min_coords = points.min(axis=0)  # (3,)
    max_coords = points.max(axis=0)  # (3,)

    # Calculate center and scale
    center = (min_coords + max_coords) / 2.0
    scale = (max_coords - min_coords).max() / 2.0  # Use max dimension for uniform scaling

    # Normalize: shift to center, then scale to [-1, 1]
    if scale > 0:
        normalized_points = (points - center) / scale
    else:
        # Handle degenerate case where all points are the same
        normalized_points = points - center

    # Create normals array filled with [0, 0, 0]
    # normals = np.zeros((N, 3), dtype=np.float32)

    # Save to npz file
    np.savez(
        filepath,
        points=normalized_points.astype(np.float32)[None],
    )

    print(f"Exported {N} normalized points to {filepath}")

def get_points_in_mask(
    points_3d: torch.Tensor,
    mask: np.ndarray,
    transform_matrix: torch.Tensor,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
    w: int,
    h: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Find 3D points that project into the masked region of a 2D image.
    
    Args:
        points_3d: (N, 3) points in world coordinates
        mask: (H, W) binary mask, 1 for region of interest
        transform_matrix: (4, 4) camera transform matrix
        fl_x, fl_y: focal lengths
        cx, cy: principal point
        w, h: image dimensions
        
    Returns:
        selected_points: (M, 3) 3D points that fall within the mask
        selected_indices: (M,) indices of selected points in original array
        image_pts: (N, 2) 2D projections of all points
        valid_mask: (N,) boolean mask for points in front of camera and inside image
    """
    # Project 3D points to 2D
    image_pts, valid_mask = project_world_to_image(
        points_3d, transform_matrix,
        fl_x, fl_y, cx, cy, w, h
    )
    # Get valid points and their indices
    valid_indices = torch.where(valid_mask)[0]
    valid_pts = image_pts[valid_mask]
    
    # Convert to pixel coordinates
    u = valid_pts[:, 0].long().clamp(0, w - 1)
    v = valid_pts[:, 1].long().clamp(0, h - 1)
    
    # Check which points fall within the mask
    mask_tensor = torch.from_numpy(mask).to(points_3d.device)
    in_mask = mask_tensor[v, u] > 0
    # Get selected indices and points
    selected_indices = valid_indices[in_mask].cpu().numpy()
    selected_points = points_3d[selected_indices].cpu().numpy()
    
    return selected_points, selected_indices, image_pts

def normalize_pointcloud(
    points: torch.Tensor,  # (N, 3) point coordinates
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Normalize point cloud to canonical space [-0.5, 0.5]^3.
    
    Args:
        points: (N, 3) point cloud in world space
        
    Returns:
        normalized_points: (N, 3) points in canonical space [-0.5, 0.5]^3
        translation: (3,) center of original points
        scale: scalar, scale factor
    
    To restore: world_points = normalized_points * scale + translation
    """
    # Calculate center (translation)
    center = points.mean(dim=0)  # (3,)
    
    # Translate to origin
    centered = points - center
    
    # Calculate scale: max extent, to fit in [-0.5, 0.5]
    max_extent = centered.abs().max()
    scale = max_extent * 2  # divide by this to get [-0.5, 0.5]
    
    # Normalize
    if scale > 1e-8:
        normalized = centered / scale
    else:
        normalized = centered
    
    return normalized, center, scale


def icp(
    src_pts: torch.Tensor, 
    target_pts: torch.Tensor,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
    with_scale: bool = True,
    trim_ratio: Optional[float] = 0.8,   
) -> tuple[Transform3d, dict]:
    """
    ICP: align src_pts -> target_pts

    Notes:
    - Keeps your Umeyama/compose/decompose untouched.
    - Uses row-vector update: x' = s * (x @ R) + t  (consistent with your current code line)
    """

    device = src_pts.device
    dtype = src_pts.dtype

    current_pts = src_pts.clone()
    prev_error = float("inf")
    converged = False

    # cumulative under the same row-vector convention:
    # x' = s_tot * (x @ R_tot) + t_tot
    cumulative_R = torch.eye(3, device=device, dtype=dtype)
    cumulative_t = torch.zeros(3, device=device, dtype=dtype)
    cumulative_s = torch.ones(1, device=device, dtype=dtype)

    with torch.no_grad():
        for iteration in range(max_iterations):
            # 1) nearest neighbors (pre-update)
            dists = torch.cdist(current_pts, target_pts)      # (N, M)
            min_dists, min_indices = dists.min(dim=1)         # (N,)
            correspondences = target_pts[min_indices]         # (N, 3)

            # 2) optional trimming for robustness
            if trim_ratio is not None and 0.0 < trim_ratio < 1.0:
                thr = torch.quantile(min_dists, trim_ratio)
                mask = min_dists <= thr
                A = correspondences[mask]
                B = current_pts[mask]
            else:
                A = correspondences
                B = current_pts

            # 3) estimate transform that maps B -> A using your Umeyama
            transform = umeyama(A, B, with_scale=with_scale)
            decomposed = decompose_transform(transform)

            R = decomposed.rotation[0]  # (3, 3)
            t = decomposed.translation[0]  # (3,)
            s = decomposed.scale[0, 0] if decomposed.scale.ndim > 1 else decomposed.scale[0]

            # 4) apply incremental update (KEEP your row-vector form)
            # x' = s * (x @ R) + t
            current_pts = s * (current_pts @ R) + t

            # 5) accumulate (MUST match the same convention)
            # old: x1 = s_tot * (x @ R_tot) + t_tot
            # new: x2 = s * (x1 @ R) + t
            # => R_tot <- R_tot @ R
            # => t_tot <- s * (t_tot @ R) + t
            cumulative_t = s * (cumulative_t @ R) + t
            cumulative_R = cumulative_R @ R
            cumulative_s = cumulative_s * s

            # 6) compute POST-update error (recompute NN after update)
            d_post = torch.cdist(current_pts, target_pts)
            post_min, _ = d_post.min(dim=1)

            if trim_ratio is not None and 0.0 < trim_ratio < 1.0:
                thr_e = torch.quantile(post_min, trim_ratio)
                error = post_min[post_min <= thr_e].mean().item()
            else:
                error = post_min.mean().item()

            # 7) check convergence
            if abs(prev_error - error) < tolerance:
                converged = True
                prev_error = error
                break

            prev_error = error

    final_transform = compose_transform(
        scale=cumulative_s,
        rotation=cumulative_R.unsqueeze(0),
        translation=cumulative_t.unsqueeze(0),
    )

    info = {
        "iterations": iteration + 1,
        "final_error": prev_error,
        "converged": converged,
        "scale": cumulative_s.detach().cpu(),
        "R": cumulative_R.detach().cpu(),
        "t": cumulative_t.detach().cpu(),
    }

    return final_transform, info


def plot_two_pointclouds(target_pts, calibrated_pts, title="", s1=2, s2=2, alpha1=0.6, alpha2=0.9):
    """
    target_pts, calibrated_pts: (N,3)/(M,3) torch or numpy
    """
    # to numpy
    if torch.is_tensor(target_pts):
        T = target_pts.detach().cpu().numpy()
    else:
        T = np.asarray(target_pts)

    if torch.is_tensor(calibrated_pts):
        C = calibrated_pts.detach().cpu().numpy()
    else:
        C = np.asarray(calibrated_pts)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(T[:, 0], T[:, 1], T[:, 2], s=s1, alpha=alpha1, label="target_pts")
    ax.scatter(C[:, 0], C[:, 1], C[:, 2], s=s2, alpha=alpha2, label="calibrated_pts")

    ax.set_title(title)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.legend(loc="upper right")

    P = np.vstack([T, C])
    mins = P.min(axis=0)
    maxs = P.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = (maxs - mins).max() / 2.0
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)

    plt.tight_layout()
    plt.show()


def calc_depth_range(
    xyz: torch.Tensor,           # (N, 3) point cloud in canonical space
    scale: torch.Tensor,         # (1, 3) or (3,) scale from SAM-3D
    mask: np.ndarray,            # (H, W) binary mask
    focal_length: float,         # focal length in pixels (fx or fy)
    margin_factor: float = 0.3,  # margin as fraction of depth
) -> tuple[float, float]:
    """
    Calculate depth range using pinhole camera model.
    
    Z₀ = f_eff × D_obj / d_px
    
    Args:
        xyz: Point cloud in canonical space (~1 unit size)
        scale: Scale factor from SAM-3D  
        mask: Binary mask of object in image
        focal_length: Focal length in pixels (fx or fy)
        margin_factor: Margin for depth range (default 0.3 = ±30%)
    
    Returns:
        (min_depth, max_depth) tuple for template viewpoint sampling
    """
    # 1. D_obj: actual object size = scale * canonical_size
    xyz = xyz.float()
    s = scale.float().flatten()[0].item()
    
    xyz_min = xyz.min(dim=0)[0]
    xyz_max = xyz.max(dim=0)[0]
    canonical_size = (xyz_max - xyz_min).max().item()  # max extent
    D_obj = s * canonical_size
    
    # 2. d_px: object size in pixels from mask bounding box
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (1.0, 3.0)  # fallback
    
    d_px = max(xs.max() - xs.min(), ys.max() - ys.min())
    
    # 3. Z₀ = f × D_obj / d_px
    Z0 = focal_length * D_obj / d_px
    
    # 4. Depth range with margin
    margin = Z0 * margin_factor
    return (float(Z0 - margin), float(Z0 + margin))
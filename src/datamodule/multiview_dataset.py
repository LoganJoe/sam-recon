"""
MultiViewDataset: Dataset for multi-view fusion training.

Loads per-view shape tokens, layout tokens, and camera poses from disk.
Supports ground truth loading from voxel.npz, voxels/*.ply, or mesh.ply files.
"""

import glob
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import utils3d
from omegaconf import DictConfig
from pytorch_lightning.trainer.states import RunningStage
from torch.utils.data import Dataset

from coach_pl.configuration import configurable
from coach_pl.datamodule import DATASET_REGISTRY

from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_rotation_6d


def build_sim3_obj2world(
    camera_transform_matrix: torch.Tensor,  
    rotation_6d: torch.Tensor,               
    translation: torch.Tensor,             
    scale: torch.Tensor,                    
    eps: float = 1e-9,
):
    device = camera_transform_matrix.device
    dtype = camera_transform_matrix.dtype

    cam_tf = camera_transform_matrix.to(device=device, dtype=dtype)
    R_c2w = cam_tf[:3, :3]
    t_c2w = cam_tf[:3, 3]


    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w
    
    
    t_obj = translation.to(device=device, dtype=dtype).view(3)
    s = scale.to(device=device, dtype=dtype).view(-1)


    S = torch.tensor(
        [[-1., 0., 0.],
            [ 0., 1., 0.],
            [ 0., 0.,-1.]],
        device=device, dtype=dtype
    )

    R_obj2sam = rotation_6d_to_matrix(rotation_6d.to(device=device, dtype=dtype).view(1, 6)).squeeze(0)

    t_col = t_obj @ S.T

    #depth transformation
    z_c = t_col[2]
    z_target = t_w2c[2]  
    k = z_target / (z_c + eps)

    R_obj2w = R_c2w @ S @ R_obj2sam
    t_obj2w = R_c2w @ ( k*(S @ t_obj)) + t_c2w
    s_global = s * k
    
    rot6d_obj2w = matrix_to_rotation_6d(R_obj2w).view(-1)

    return s_global, rot6d_obj2w, t_obj2w


def mesh_to_voxel(
    mesh_path: Path,
    voxel_resolution: int = 64,
    bounds: Tuple[float, float] = (-0.5, 0.5),
) -> torch.Tensor:
    """
    Convert mesh.ply to voxel occupancy grid.

    Args:
        mesh_path: Path to mesh.ply file
        voxel_resolution: Resolution of voxel grid (default 64^3)
        bounds: Coordinate bounds for voxelization

    Returns:
        (R, R, R) binary voxel occupancy tensor
    """
    try:
        import open3d as o3d
    except ImportError:
        raise ImportError("open3d is required for mesh voxelization. Install with: pip install open3d")

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))

    # Clamp vertices to bounds
    vertices = np.clip(np.asarray(mesh.vertices), bounds[0] + 1e-6, bounds[1] - 1e-6)
    mesh.vertices = o3d.utility.Vector3dVector(vertices)

    # Create voxel grid
    voxel_size = (bounds[1] - bounds[0]) / voxel_resolution
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh,
        voxel_size=voxel_size,
        min_bound=(bounds[0], bounds[0], bounds[0]),
        max_bound=(bounds[1], bounds[1], bounds[1]),
    )

    # Convert to occupancy tensor
    occupancy = torch.zeros(voxel_resolution, voxel_resolution, voxel_resolution, dtype=torch.float32)
    for voxel in voxel_grid.get_voxels():
        idx = voxel.grid_index
        if all(0 <= i < voxel_resolution for i in idx):
            occupancy[idx[0], idx[1], idx[2]] = 1.0

    return occupancy


def load_voxel_from_ply(
    file_path: Path,
    voxel_resolution: int = 64,
) -> Optional[torch.Tensor]:
    """
    Load voxel grid from PLY file containing voxel centers.

    The PLY file contains voxel center coordinates in [-0.5, 0.5] range.

    Args:
        file_path: Path to PLY file with voxel center coordinates
        voxel_resolution: Voxel resolution (default 64)

    Returns:
        (R, R, R) voxel tensor or None if loading fails
    """
    try:
        # Read vertices from PLY file
        vertices, _ = utils3d.io.read_ply(str(file_path))

        # Convert voxel centers to occupancy grid
        # Coordinates are in [-0.5, 0.5], convert to [0, resolution-1] indices
        voxel = torch.zeros(voxel_resolution, voxel_resolution, voxel_resolution, dtype=torch.float32)

        # Convert to grid indices: (v + 0.5) * resolution
        indices = ((vertices + 0.5) * voxel_resolution).astype(np.int32)
        indices = np.clip(indices, 0, voxel_resolution - 1)

        # Set occupied voxels
        voxel[indices[:, 0], indices[:, 1], indices[:, 2]] = 1.0

        return voxel

    except Exception as e:
        print(f"Warning: Failed to load voxel from {file_path}: {e}")
        return None


def load_gt_latent(
    scene_dir: Path,
    latent_dir: str = "ss_latents/ss_encoder",
) -> Optional[torch.Tensor]:
    """
    Load ground truth latent from NPZ file.

    The latent file is located at:
        {data_root}/{latent_dir}/{scene_id}.npz

    Args:
        scene_dir: Scene directory path (e.g., .../renders/{scene_id})
        latent_dir: Relative path from data root to latent directory

    Returns:
        (C, H, W, D) latent tensor (e.g., (8, 16, 16, 16)), or None if not found
    """
    scene_id = scene_dir.name

    # Navigate from scene_dir to data_root
    # scene_dir is like: {data_root}/renders/{scene_id}
    # We need: {data_root}/{latent_dir}/{scene_id}.npz
    data_root = scene_dir.parent.parent
    latent_path = data_root / latent_dir / f"{scene_id}.npz"

    if not latent_path.exists():
        return None

    try:
        data = np.load(str(latent_path))
        # The latent is stored under 'mean' key
        if "mean" in data:
            latent = torch.from_numpy(data["mean"]).float()
        else:
            # Try first key
            key = list(data.keys())[0]
            latent = torch.from_numpy(data[key]).float()
        
        latent = latent.reshape(latent.shape[0], -1).permute(1, 0)
        
        return latent
    except Exception as e:
        print(f"Warning: Failed to load latent from {latent_path}: {e}")
        return None



class DummyMultiViewDataset(Dataset):
    """
    Dummy dataset for testing.

    Generates random tensors matching expected data format.
    """

    def __init__(
        self,
        num_samples: int = 100,
        num_views: int = 4,
        num_shape_tokens: int = 4096,
        shape_channels: int = 8,
        layout_channels: int = 13,
        voxel_resolution: int = 64,
    ):
        self.num_samples = num_samples
        self.num_views = num_views
        self.num_shape_tokens = num_shape_tokens
        self.shape_channels = shape_channels
        self.layout_channels = layout_channels
        self.voxel_resolution = voxel_resolution

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        V = self.num_views
        N = self.num_shape_tokens
        C_shape = self.shape_channels
        C_layout = self.layout_channels

        # Generate random inputs
        shape_tokens = torch.randn(V, N, C_shape)
        layout_tokens = torch.randn(V, C_layout)
        camera_poses = torch.eye(4).unsqueeze(0).repeat(V, 1, 1)
        camera_poses[:, :3, 3] = torch.randn(V, 3)

        # Generate random ground truth
        gt_shape = torch.randn(N, C_shape)
        gt_rotation = torch.randn(6)
        gt_translation = torch.randn(3)
        gt_scale = torch.ones(3) + 0.1 * torch.randn(3)
        gt_voxel = torch.zeros(self.voxel_resolution, self.voxel_resolution, self.voxel_resolution)


        return {
            "shape_tokens": shape_tokens,
            "layout_tokens": layout_tokens,
            "camera_poses": camera_poses,
            "gt_shape": gt_shape,
            "gt_rotation": gt_rotation,
            "gt_translation": gt_translation,
            "gt_scale": gt_scale,
            "gt_voxel": gt_voxel,
        }


@DATASET_REGISTRY.register()
class MultiViewDataset(Dataset):
    """
    Dataset for multi-view fusion training.

    Loads per-view shape tokens, layout tokens (RTS), and camera poses from disk.

    Data format (per scene directory):
        - transforms.json: Camera poses in NeRF/Blender format
        - XXX.pth: Per-view SAM3D outputs containing:
            - shape: (1, 4096, 8) shape tokens
            - 6drotation_normalized: (1, 1, 6) 6D rotation
            - translation: (1, 3) translation
            - scale: (1, 3) scale
            - translation_scale: (1, 1, 1) translation scale factor
    """

    @configurable
    def __init__(
        self,
        stage: RunningStage,
        data_root: str,
        num_views: int,
        num_shape_tokens: int,
        shape_channels: int,
        layout_channels: int,
        view_selection: str = "random",
        train_split: float = 0.9,
        val_split: float = 0.05,
        transform: Optional[Any] = None,
        load_gt_voxel: bool = True,
        voxel_resolution: int = 64,
        latent_dir: str = "ss_latents/ss_encoder",
    ):
        """
        Initialize the dataset.

        Args:
            stage: Training stage (TRAINING, VALIDATING, TESTING)
            data_root: Root directory for data
            num_views: Number of views per sample
            num_shape_tokens: Number of shape tokens (4096)
            shape_channels: Shape token channels (8)
            layout_channels: Layout token channels (13)
            view_selection: "random" or "uniform" view selection strategy
            train_split: Fraction of data for training
            val_split: Fraction of data for validation
            transform: Optional transform/augmentation to apply
            load_gt_voxel: Whether to load ground truth voxel grids
            voxel_resolution: Resolution for voxel grids (default 64)
            latent_dir: Relative path from data root to latent directory
        """
        self.stage = stage
        self.data_root = Path(data_root)
        self.num_views = num_views
        self.num_shape_tokens = num_shape_tokens
        self.shape_channels = shape_channels
        self.layout_channels = layout_channels
        self.view_selection = view_selection
        self.transform = transform
        self.load_gt_voxel_flag = load_gt_voxel
        self.voxel_resolution = voxel_resolution
        self.latent_dir = latent_dir

        # Discover scenes
        self.scenes = self._discover_scenes()

        # Split data based on stage
        self.scenes = self._split_data(self.scenes, stage, train_split, val_split)

        # Cache for transforms.json
        self._camera_cache: Dict[str, Dict] = {}

    def _discover_scenes(self) -> List[Path]:
        """Discover all valid scene directories."""
        scenes = []
        if not self.data_root.exists():
            print(f"Warning: Data root {self.data_root} does not exist. Using dummy data.")
            return scenes

        for scene_dir in sorted(self.data_root.iterdir()):
            if not scene_dir.is_dir():
                continue

            # Check for required files
            transforms_path = scene_dir / "transforms.json"
            if not transforms_path.exists():
                continue
            
            latent_path = self.data_root.parent / self.latent_dir / f"{scene_dir.name}.npz"
            if not latent_path.exists():
                continue
            
            pth_num = len(list(scene_dir.glob('*.pth')))
            image_num = len(list(scene_dir.glob('*.png')))
            
            if pth_num == image_num:
                scenes.append(scene_dir)

        return scenes * 10

    def _split_data(
        self,
        scenes: List[Path],
        stage: RunningStage,
        train_split: float,
        val_split: float,
    ) -> List[Path]:
        """Split scenes into train/val/test sets."""
        if not scenes:
            return scenes

        # Deterministic shuffle based on scene names
        sorted_scenes = sorted(scenes, key=lambda x: x.name)
        n_total = len(sorted_scenes)
        n_train = int(n_total * train_split)
        n_val = int(n_total * val_split)

        if stage == RunningStage.TRAINING:
            return sorted_scenes[:n_train]
        elif stage == RunningStage.VALIDATING:
            return sorted_scenes[n_train : n_train + n_val]
        else:  # TESTING
            return sorted_scenes[n_train + n_val :]

    def _load_camera_transforms(self, scene_dir: Path) -> Dict:
        """Load and cache camera transforms from transforms.json."""
        scene_name = scene_dir.name
        if scene_name not in self._camera_cache:
            transforms_path = scene_dir / "transforms.json"
            with open(transforms_path, "r") as f:
                self._camera_cache[scene_name] = json.load(f)
        return self._camera_cache[scene_name]

    def _select_view_indices(self, num_available: int) -> List[int]:
        """Select view indices based on view_selection strategy."""
        if self.view_selection == "random":
            # Random selection during training
            if self.stage == RunningStage.TRAINING:
                indices = random.sample(range(num_available), min(self.num_views, num_available))
            else:
                # Deterministic for val/test: uniform spacing
                step = num_available / self.num_views
                indices = [int(i * step) for i in range(self.num_views)]
        elif self.view_selection == "uniform":
            # Uniformly spaced views
            step = num_available / self.num_views
            indices = [int(i * step) for i in range(self.num_views)]
        else:
            # Default: first N views
            indices = list(range(min(self.num_views, num_available)))

        return sorted(indices)

    def _load_view_data(self, pth_path: Path) -> Dict[str, torch.Tensor]:
        """Load per-view data from .pth file."""
        data = torch.load(pth_path, weights_only=False, map_location="cpu")

        # Extract shape tokens: (1, 4096, 8) -> (4096, 8)
        shape_tokens = data["shape"].squeeze(0)

        # Extract layout components
        # 6drotation_normalized: (1, 1, 6) -> (6,)
        rotation_6d = data["6drotation_normalized"].squeeze()
        # translation: (1, 3) -> (3,)
        translation = data["translation"].squeeze()
        # scale: (1, 3) -> (3,)
        scale = data["scale"].squeeze()


        return {
            "shape_tokens": shape_tokens,
            "rotation_6d": rotation_6d,
            "translation": translation,
            "scale": scale,
        }

    def _get_camera_matrix(self, transforms_data: Dict, view_idx: int) -> torch.Tensor:
        """Extract camera-to-world matrix for a specific view."""
        frame = transforms_data["frames"][view_idx]
        c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
        return c2w

    def __len__(self) -> int:
        if not self.scenes:
            # Fall back to dummy data
            return 100 if self.stage == RunningStage.TRAINING else 20
        return len(self.scenes)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if not self.scenes:
            # Fall back to dummy data
            dummy = DummyMultiViewDataset(
                num_views=self.num_views,
                num_shape_tokens=self.num_shape_tokens,
                shape_channels=self.shape_channels,
                layout_channels=self.layout_channels,
                voxel_resolution=self.voxel_resolution,
            )
            return dummy[idx % len(dummy)]

        scene_dir = self.scenes[idx]

        # Load camera transforms
        transforms_data = self._load_camera_transforms(scene_dir)
        num_frames = len(transforms_data["frames"])

        # Select views
        view_indices = self._select_view_indices(num_frames)

        # Load data for each view
        shape_tokens_list = []
        camera_poses_list = []
        rotations_list = []
        translations_list = []
        scales_list = []

        for view_idx in view_indices:
            camera_poses = self._get_camera_matrix(transforms_data, view_idx)
            # Construct .pth path
            pth_path = scene_dir / f"{view_idx:03d}.pth"
            if not pth_path.exists():
                # Try alternative naming
                pth_path = scene_dir / f"{view_idx}.pth"

            if pth_path.exists():
                view_data = self._load_view_data(pth_path)
                
                scale, rotation_6d, translation = build_sim3_obj2world(
                    camera_poses,
                    view_data["rotation_6d"],
                    view_data["translation"],
                    view_data["scale"],
                )
                
                shape_tokens_list.append(view_data["shape_tokens"])
                rotations_list.append(rotation_6d)
                translations_list.append(translation)
                scales_list.append(scale)
            else:
                raise FileNotFoundError(f"View file not found: {pth_path}")
            
            camera_poses_list.append(camera_poses)

        # Stack into tensors
        shape_tokens = torch.stack(shape_tokens_list)  # (V, N, 8)
        camera_poses = torch.stack(camera_poses_list)  # (V, 4, 4)
        rotations = torch.stack(rotations_list)      # (V, 6)
        translations = torch.stack(translations_list)  # (V, 3)
        scales = torch.stack(scales_list)            # (V, 3)

        gt_translation = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        gt_scale = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        gt_rotation = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        gt_shape = load_gt_latent(scene_dir, self.latent_dir)

        sample = {
            "shape_tokens": shape_tokens,
            "camera_poses": camera_poses,
            "rotations": rotations,
            "translations": translations,
            "scales": scales,
            "gt_shape": gt_shape,
            "gt_rotation": gt_rotation,
            "gt_translation": gt_translation,
            "gt_scale": gt_scale,
        }

        # Apply transform if available
        if self.transform is not None:
            sample = self.transform(sample)
            
        if self.stage != RunningStage.TRAINING:
            sample["scene_id"] = scene_dir.name
            sample["view_indices"] = torch.tensor(view_indices)

        return sample

    @classmethod
    def from_config(cls, cfg: DictConfig, stage: RunningStage) -> Dict[str, Any]:
        """Extract parameters from config."""
        from .transform import MultiViewAugmentation

        dm_cfg = cfg.DATAMODULE
        model_cfg = cfg.MODEL

        # Create transform for training only
        transform = None
        if stage == RunningStage.TRAINING and cfg.AUGMENTATION.ENABLED:
            transform = MultiViewAugmentation.from_config(cfg)

        return {
            "stage": stage,
            "data_root": dm_cfg.DATA_ROOT,
            "num_views": dm_cfg.NUM_VIEWS,
            "num_shape_tokens": model_cfg.SHAPE_TOKEN.NUM_TOKENS,
            "shape_channels": model_cfg.SHAPE_TOKEN.IN_CHANNELS,
            "layout_channels": model_cfg.LAYOUT_TOKEN.IN_CHANNELS,
            "view_selection": dm_cfg.VIEW_SELECTION,
            "train_split": dm_cfg.TRAIN_SPLIT,
            "val_split": dm_cfg.VAL_SPLIT,
            "transform": transform,
            "load_gt_voxel": dm_cfg.get("LOAD_GT_VOXEL", True),
            "voxel_resolution": dm_cfg.get("VOXEL_RESOLUTION", 64),
            "latent_dir": dm_cfg.get("LATENT_DIR", "ss_latents/ss_encoder"),
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate function for DataLoader.

        Handles variable number of views due to view dropout by padding.
        Returns a view_mask tensor indicating valid views.
        """
        result = {}

        # Keys that vary with view count
        view_keys = ["shape_tokens", "camera_poses", "view_indices", "rotations", "translations", "scales"]

        # Keys that are per-sample (not per-view)
        sample_keys = ["gt_shape", "gt_rotation", "gt_translation", "gt_scale"]

        # Find max number of views in this batch
        max_views = max(sample["shape_tokens"].shape[0] for sample in batch)

        # Pad view-dependent tensors
        for key in view_keys:
            if key not in batch[0]:
                continue

            tensors = []
            for sample in batch:
                tensor = sample[key]
                num_views = tensor.shape[0]

                if num_views < max_views:
                    # Pad with zeros
                    pad_shape = list(tensor.shape)
                    pad_shape[0] = max_views - num_views
                    padding = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
                    tensor = torch.cat([tensor, padding], dim=0)

                tensors.append(tensor)

            result[key] = torch.stack(tensors)

        # Create view mask: (B, V) boolean tensor indicating valid views
        view_mask = torch.zeros(len(batch), max_views, dtype=torch.bool)
        for i, sample in enumerate(batch):
            num_views = sample["shape_tokens"].shape[0]
            view_mask[i, :num_views] = True
        result["view_mask"] = view_mask

        # Stack sample-level tensors (no padding needed)
        for key in sample_keys:
            if key in batch[0]:
                result[key] = torch.stack([sample[key] for sample in batch])

        # Keep non-tensor items as lists
        if "scene_id" in batch[0]:
            result["scene_id"] = [sample["scene_id"] for sample in batch]

        return result

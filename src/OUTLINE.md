# Multi-View Late Fusion Training Code Outline

## Overview

This training code implements **Late Fusion** for multi-view 3D reconstruction using the **Mixture of Transformers (MoT)** architecture from SAM-3D Objects.

**Input**: Per-view shape tokens + layout tokens + camera poses from SAM-3D stage 1
**Output**: Global shape tokens + global RTS in world coordinates

**Framework**: coach_pl (PyTorch Lightning-based)

---

## Architecture: MoT with Camera Conditioning

Following SAM-3D Objects Geometry Model:
- **Multi-Modal Self-Attention** between shape and layout tokens (with stop gradient mask)
- **Cross-Attention** to camera pose encoding (conditioning, like Image/Point Encoder in SAM-3D)
- **Separate FFN** per modality

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              INPUT ENCODING                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Per-View Inputs:                                                            │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐                     │
│  │ Shape Tokens │   │ Layout Token │   │ Camera Pose  │                     │
│  │  (4096, 8)   │   │    (13,)     │   │    (4x4)     │                     │
│  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘                     │
│         │                  │                  │                              │
│         ▼                  ▼                  ▼                              │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐                     │
│  │ Shape Encoder│   │Layout Encoder│   │Camera Encoder│                     │
│  │  8 → D       │   │  13 → D      │   │ Fourier → D  │                     │
│  │ + 3D Pos Emb │   │              │   │              │                     │
│  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘                     │
│         │                  │                  │                              │
│         ▼                  ▼                  ▼                              │
│   (V×N_s, D)          (V×1, D)           (V, D)                             │
│   Shape Tokens       Layout Tokens     Camera Features                      │
│                                        (Conditioning)                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MoT BLOCK × N (with Camera Conditioning)                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │ 1. MULTI-MODAL SELF-ATTENTION (Shape ↔ Layout)                        │  │
│  │                                                                        │  │
│  │    Attention Mask:                                                     │  │
│  │                    Key                                                 │  │
│  │              ┌───────────┬───────────┐                                 │  │
│  │              │   Shape   │  Layout   │                                 │  │
│  │         ┌────┼───────────┼───────────┤                                 │  │
│  │   Query │Shape│  ATTEND  │  ATTEND   │                                 │  │
│  │         ├────┼───────────┼───────────┤                                 │  │
│  │         │Layout│STOP GRAD│  ATTEND   │                                 │  │
│  │         └────┴───────────┴───────────┘                                 │  │
│  │                                                                        │  │
│  │    - Shape queries: attend to all (normal gradients)                   │  │
│  │    - Layout queries: attend to all, but detach(shape_k, shape_v)       │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                    │                                         │
│                                    ▼                                         │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │ 2. CROSS-ATTENTION TO CAMERA (Conditioning)                           │  │
│  │                                                                        │  │
│  │    Q: Shape/Layout tokens (each view's tokens)                         │  │
│  │    K, V: Camera features (per-view camera encoding)                    │  │
│  │                                                                        │  │
│  │    - Provides geometric context to each view                           │  │
│  │    - View i's tokens cross-attend to Camera i                          │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                    │                                         │
│                                    ▼                                         │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │ 3. SEPARATE FFN (MoT Style)                                           │  │
│  │                                                                        │  │
│  │    ┌─────────────────┐         ┌─────────────────┐                    │  │
│  │    │   Shape FFN     │         │   Layout FFN    │                    │  │
│  │    │  D → 4D → D     │         │  D → 4D → D     │                    │  │
│  │    └─────────────────┘         └─────────────────┘                    │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│                         (Repeat × NUM_BLOCKS)                                │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CROSS-VIEW FUSION + OUTPUT                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Shape Tokens (V×N_s, D)                    Layout Tokens (V, D)            │
│         │                                          │                         │
│         ▼                                          ▼                         │
│  ┌─────────────────────┐                  ┌─────────────────────┐           │
│  │ Cross-View Attention│                  │ Confidence-Weighted │           │
│  │ with Agent Tokens   │                  │    Aggregation      │           │
│  │                     │                  │                     │           │
│  │ 64 learnable queries│                  │ Predict confidence  │           │
│  │ → upsample to 4096  │                  │ per view, weighted  │           │
│  └──────────┬──────────┘                  │ average on SO(3)    │           │
│             │                             └──────────┬──────────┘           │
│             ▼                                        ▼                       │
│  ┌─────────────────────┐                  ┌─────────────────────┐           │
│  │   Shape Decoder     │                  │   Layout Decoder    │           │
│  │   D → 8             │                  │   R: D → 6 (6D rot) │           │
│  └──────────┬──────────┘                  │   t: D → 3          │           │
│             │                             │   s: D → 3          │           │
│             ▼                             └──────────┬──────────┘           │
│  ┌─────────────────────┐                            ▼                       │
│  │  Global Shape       │                  ┌─────────────────────┐           │
│  │  (4096, 8)          │                  │  Global RTS         │           │
│  └─────────────────────┘                  │  R:(6,) t:(3,) s:(3)│           │
│                                           └─────────────────────┘           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Directory Structure (Aligned with coach_pl & sam3d_objects)

```
/root/sam-3d-dev/src/
├── config/
│   ├── default.yaml                      # Base config with _BASE_ support
│   └── experiments/
│       └── debug.yaml                    # Debug config inherits from default
│
├── model/
│   ├── __init__.py
│   ├── build.py                          # MODEL_REGISTRY + build_model()
│   │
│   ├── mot_fusion/                       # Main model package
│   │   ├── __init__.py
│   │   ├── mot_fusion_model.py           # Main MoTFusionModel nn.Module
│   │   │
│   │   ├── modules/                      # Reusable components
│   │   │   ├── __init__.py
│   │   │   ├── attention.py              # Extends MOTMultiHeadSelfAttention
│   │   │   ├── transformer_blocks.py     # Extends MOTModulatedTransformerCrossBlock
│   │   │   ├── embedders.py              # Shape/Layout/Camera encoders
│   │   │   └── cross_view_fusion.py      # Agent tokens + aggregation
│   │   │
│   │   └── latent_mapping/               # Input/Output projections
│   │       ├── __init__.py
│   │       ├── shape_mapping.py          # ShapeLatentMapping (like latent_mapping in sam3d)
│   │       └── layout_mapping.py         # LayoutLatentMapping
│   │
│   └── decoders/
│       ├── __init__.py
│       ├── shape_decoder.py              # D → 8 shape tokens
│       └── layout_decoder.py             # D → RTS (6D rot, 3 trans, 3 scale)
│
├── criterion/
│   ├── __init__.py
│   ├── build.py                          # CRITERION_REGISTRY + build_criterion()
│   ├── fusion_loss.py                    # Combined loss (shape + pose)
│   └── components/
│       ├── __init__.py
│       ├── shape_loss.py                 # MSE on shape tokens
│       ├── rotation_loss.py              # Geodesic loss (uses PyTorch3D)
│       └── translation_scale_loss.py     # L1/L2 on trans/scale
│
├── module/
│   ├── __init__.py
│   ├── build.py                          # MODULE_REGISTRY + build_module()
│   └── fusion_module.py                  # FusionModule(pl.LightningModule)
│                                         # Uses @configurable pattern
│
├── data/
│   ├── __init__.py
│   ├── build.py                          # DATAMODULE_REGISTRY + build_datamodule()
│   ├── datamodule/
│   │   ├── __init__.py
│   │   └── multiview_datamodule.py       # pl.LightningDataModule
│   │
│   ├── dataset/
│   │   ├── __init__.py
│   │   └── multiview_dataset.py          # torch.utils.data.Dataset
│   │
│   └── transform/
│       ├── __init__.py
│       └── augmentation.py               # World rotation, camera noise, view dropout
│
├── evaluator/
│   ├── __init__.py
│   └── reconstruction_evaluator.py       # Metrics: shape MSE, rotation error, etc.

```

---

## Configuration System

Following coach_pl's CfgNode pattern with `_BASE_` inheritance:

### config/default.yaml
```yaml
# Base configuration for Multi-View Fusion

MODULE:
  NAME: "FusionModule"

MODEL:
  NAME: "MoTFusionModel"
  D_MODEL: 768
  NUM_HEADS: 12                # 768 / 12 = 64 dim per head
  NUM_BLOCKS: 12
  MLP_RATIO: 4.0
  USE_CHECKPOINT: false
  USE_ROPE: false
  QK_RMS_NORM: true
  QK_RMS_NORM_CROSS: true
  SHARE_MOD: false

  # Latent names for MoT (following sam3d_objects pattern)
  LATENT_NAMES: ["shape", "layout"]
  PROTECT_MODALITY_LIST: ["shape"]  # Shape protected from layout gradients

  SHAPE_TOKEN:
    IN_CHANNELS: 8
    NUM_TOKENS: 4096             # 16×16×16
    DOWNSAMPLE: 4                # 4096 → 1024 for efficiency
    DOWNSAMPLE_METHOD: "conv3d"
    UPSAMPLE_METHOD: "conv3d_transpose"

  LAYOUT_TOKEN:
    IN_CHANNELS: 13              # 6D rot + 3 trans + 3 scale + 1 trans_scale

  CAMERA_ENCODER:
    TYPE: "fourier"
    FREQUENCY_EMBEDDING_SIZE: 256

  CROSS_VIEW_FUSION:
    NUM_AGENT_TOKENS: 64
    NUM_LAYERS: 2

  POSE_FUSION:
    METHOD: "confidence_weighted"
    ROTATION_REPR: "6d_continuous"

CRITERION:
  NAME: "FusionLoss"
  SHAPE_WEIGHT: 1.0
  ROTATION_WEIGHT: 0.5           # Geodesic loss
  TRANSLATION_WEIGHT: 0.3
  SCALE_WEIGHT: 0.2
  CONSISTENCY_WEIGHT: 0.1

DATA:
  NAME: "MultiViewDataModule"
  DATA_ROOT: ./datasets/ObjaverseXL_sketchfab/renders
  NUM_VIEWS: 4
  VIEW_SELECTION: "random"
  TRAIN_SPLIT: 0.9
  VAL_SPLIT: 0.05
  TEST_SPLIT: 0.05
  NUM_WORKERS: 8
  PIN_MEMORY: true

AUGMENTATION:
  ENABLED: true
  CAMERA_ROTATION_RANGE: 5.0     # degrees
  CAMERA_TRANSLATION_RANGE: 0.05
  WORLD_ROTATION_RANGE: 180.0    # Full SO(3)
  WORLD_TRANSLATION_RANGE: 0.3
  WORLD_SCALE_JITTER: 0.15
  VIEW_DROPOUT_PROB: 0.15
  MIN_VIEWS: 2
  TOKEN_NOISE_STD: 0.005

TRAINING:
  BATCH_SIZE: 8
  MAX_EPOCHS: 150

  OPTIMIZER:
    NAME: "AdamW"
    LR: 2e-4
    WEIGHT_DECAY: 0.05
    BETAS: [0.9, 0.999]

  SCHEDULER:
    NAME: "warmup_cosine"
    WARMUP_EPOCHS: 10
    MIN_LR: 1e-6

  GRADIENT_CLIP: 1.0

TRAINER:
  ACCELERATOR: "gpu"
  DEVICES: 4
  STRATEGY: "ddp"
  PRECISION: "bf16-mixed"
  ACCUMULATE_GRAD_BATCHES: 2     # Effective batch = 64

  CHECKPOINT:
    DIRPATH: ./checkpoints
    SAVE_TOP_K: 3
    MONITOR: "val/loss"
    MODE: "min"

  LOGGER:
    TYPE: "tensorboard"
    SAVE_DIR: ./logs
```

### config/experiments/debug.yaml
```yaml
_BASE_: ../default.yaml

# Override for debugging
MODEL:
  NUM_BLOCKS: 2
  D_MODEL: 256
  NUM_HEADS: 4

DATA:
  NUM_VIEWS: 2
  NUM_WORKERS: 0

TRAINING:
  BATCH_SIZE: 2
  MAX_EPOCHS: 5

TRAINER:
  DEVICES: 1
  ACCUMULATE_GRAD_BATCHES: 1
```

---

## Key Implementation Patterns

### 1. Module Registration (following coach_pl)

```python
# src/module/fusion_module.py
from coach_pl.module import MODULE_REGISTRY
from coach_pl.configuration import configurable
from omegaconf import DictConfig
import pytorch_lightning as pl

@MODULE_REGISTRY.register()
class FusionModule(pl.LightningModule):
    @configurable
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer_cfg: DictConfig,
        scheduler_cfg: DictConfig,
    ):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg
        self.save_hyperparameters(ignore=["model", "criterion"])

    @classmethod
    def from_config(cls, cfg: DictConfig) -> dict:
        from src.model.build import build_model
        from src.criterion.build import build_criterion
        return {
            "model": build_model(cfg),
            "criterion": build_criterion(cfg),
            "optimizer_cfg": cfg.TRAINING.OPTIMIZER,
            "scheduler_cfg": cfg.TRAINING.SCHEDULER,
        }

    def training_step(self, batch, batch_idx):
        outputs = self.model(batch)
        loss_dict = self.criterion(outputs, batch)
        self.log_dict({f"train/{k}": v for k, v in loss_dict.items()})
        return loss_dict["total"]

    def validation_step(self, batch, batch_idx):
        outputs = self.model(batch)
        loss_dict = self.criterion(outputs, batch)
        self.log_dict({f"val/{k}": v for k, v in loss_dict.items()})
        return loss_dict["total"]
```

### 2. MoT Multi-Modal Attention (extending sam3d_objects)

```python
# src/model/mot_fusion/modules/attention.py
from sam3d_objects.model.backbone.tdfy_dit.modules.attention import (
    MOTMultiHeadSelfAttention,
    MultiHeadAttention,
    scaled_dot_product_attention,
)

class FusionMOTMultiHeadSelfAttention(MOTMultiHeadSelfAttention):
    """
    Extended MoT attention for multi-view fusion.
    Inherits stop-gradient behavior from sam3d_objects.

    Shape tokens: full attention to all (protected modality)
    Layout tokens: attend to all, but detach(shape_k, shape_v)
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        latent_names: List[str],
        protect_modality_list: List[str] = ["shape"],
        qk_rms_norm: bool = True,
        **kwargs,
    ):
        super().__init__(
            channels=channels,
            num_heads=num_heads,
            latent_names=latent_names,
            protect_modality_list=protect_modality_list,
            qk_rms_norm=qk_rms_norm,
            **kwargs,
        )

    # Inherits mm_scale_dot_product_attention from parent
    # which handles:
    # - Protected modality (shape) only attends to itself
    # - Other modalities attend to all with detached protected keys/values
```

### 3. Camera Encoder (Fourier embedding)

```python
# src/model/mot_fusion/modules/embedders.py
from sam3d_objects.model.backbone.tdfy_dit.models.timestep_embedder import TimestepEmbedder

class CameraEncoder(nn.Module):
    """
    Encodes camera pose (4x4 matrix) into conditioning features.
    Uses Fourier embedding similar to TimestepEmbedder.
    """

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        # Flatten 4x4 -> 16, then Fourier embed
        self.pose_dim = 16  # 4x4 flattened
        self.freq_embedder = TimestepEmbedder(
            hidden_size=hidden_size,
            frequency_embedding_size=frequency_embedding_size,
        )
        # Additional MLP to handle pose structure
        self.pose_mlp = nn.Sequential(
            nn.Linear(self.pose_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.fuse = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, camera_poses: torch.Tensor) -> torch.Tensor:
        """
        Args:
            camera_poses: (B, V, 4, 4) camera-to-world matrices
        Returns:
            (B, V, D) camera features
        """
        B, V = camera_poses.shape[:2]
        poses_flat = camera_poses.reshape(B * V, -1)  # (B*V, 16)

        # Fourier embed the pose elements
        freq_feat = self.freq_embedder(poses_flat.mean(dim=-1))  # Use mean as scalar
        pose_feat = self.pose_mlp(poses_flat)

        combined = torch.cat([freq_feat, pose_feat], dim=-1)
        out = self.fuse(combined)
        return out.reshape(B, V, -1)
```

### 4. Latent Mapping (following sam3d_objects pattern)

```python
# src/model/mot_fusion/latent_mapping/shape_mapping.py
class ShapeLatentMapping(nn.Module):
    """
    Maps shape tokens to/from model dimension.
    Follows sam3d_objects latent_mapping pattern.
    """

    def __init__(
        self,
        in_channels: int,       # 8
        model_channels: int,    # 768
        num_tokens: int,        # 4096
        downsample: int = 4,    # 4096 -> 1024
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.num_tokens = num_tokens
        self.downsample = downsample

        # Input projection
        self.input_proj = nn.Linear(in_channels, model_channels)

        # 3D positional embedding (16x16x16 grid)
        self.pos_emb = nn.Parameter(
            torch.randn(num_tokens, model_channels) * 0.02
        )

        # Downsampling (optional, for efficiency)
        if downsample > 1:
            self.downsample_conv = nn.Conv3d(
                model_channels, model_channels,
                kernel_size=downsample, stride=downsample
            )
            self.upsample_conv = nn.ConvTranspose3d(
                model_channels, model_channels,
                kernel_size=downsample, stride=downsample
            )

    def to_input(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, 8) -> (B, N', D)"""
        x = self.input_proj(x) + self.pos_emb
        if self.downsample > 1:
            # Reshape to 3D, downsample, flatten
            B, N, D = x.shape
            side = int(round(N ** (1/3)))
            x = x.reshape(B, side, side, side, D).permute(0, 4, 1, 2, 3)
            x = self.downsample_conv(x)
            x = x.permute(0, 2, 3, 4, 1).reshape(B, -1, D)
        return x

    def to_output(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N', D) -> (B, N, 8)"""
        if self.downsample > 1:
            B, N_down, D = x.shape
            side_down = int(round(N_down ** (1/3)))
            x = x.reshape(B, side_down, side_down, side_down, D).permute(0, 4, 1, 2, 3)
            x = self.upsample_conv(x)
            x = x.permute(0, 2, 3, 4, 1).reshape(B, -1, D)
        return self.output_proj(x)
```

### 5. Rotation Utilities (using PyTorch3D)

```python
# src/criterion/components/rotation_loss.py
from pytorch3d.transforms import (
    rotation_6d_to_matrix,
    matrix_to_rotation_6d,
    so3_relative_angle,
)

def geodesic_loss(pred_rot6d: torch.Tensor, gt_rot6d: torch.Tensor) -> torch.Tensor:
    """
    Geodesic loss on SO(3).

    Args:
        pred_rot6d: (B, 6) predicted 6D rotation
        gt_rot6d: (B, 6) ground truth 6D rotation
    Returns:
        (B,) geodesic distance in radians
    """
    pred_mat = rotation_6d_to_matrix(pred_rot6d)
    gt_mat = rotation_6d_to_matrix(gt_rot6d)
    return so3_relative_angle(pred_mat, gt_mat)


def orthogonalize_6d(rot6d: torch.Tensor) -> torch.Tensor:
    """
    Orthogonalize 6D rotation representation using Gram-Schmidt.
    """
    mat = rotation_6d_to_matrix(rot6d)
    return matrix_to_rotation_6d(mat)
```

---

## Data Format

```
<DATA_ROOT>/
├── scene_001/
│   ├── transforms.json          # Camera poses (Blender format)
│   ├── 000.pt                   # SAM3D output: {shape_tokens, 6drot, trans, scale, trans_scale}
│   ├── 001.pt
│   └── mesh.ply                 # GT mesh (evaluation)
├── scene_002/
└── ...
```

### Per-view .pt file format:
```python
{
    "shape_tokens": torch.Tensor,    # (4096, 8)
    "rotation_6d": torch.Tensor,     # (6,)
    "translation": torch.Tensor,     # (3,)
    "scale": torch.Tensor,           # (3,)
    "trans_scale": torch.Tensor,     # (1,)
}
```

---

## Implementation Phases

### Phase 1: Core Infrastructure
- [x] Directory structure
- [x] Config system (CfgNode with _BASE_)
- [x] MODULE_REGISTRY, MODEL_REGISTRY, CRITERION_REGISTRY (via coach_pl)
- [x] build_module(), build_model(), build_criterion() (via coach_pl)
- [x] Basic FusionModule (pl.LightningModule)
- [x] train.py entry point (in teh root)

### Phase 2: Data Pipeline
- [x] MultiViewDataset (torch Dataset)
- [x] MultiViewDataModule (pl.LightningDataModule)
- [x] Camera pose loading (transforms.json)
- [x] Basic augmentation (view dropout, noise)

### Phase 3: Model Components
- [x] ShapeLatentMapping / LayoutLatentMapping
- [x] CameraEncoder (Fourier embedding)
- [x] FusionMOTMultiHeadSelfAttention (extends sam3d_objects)
- [x] MOTFusionTransformerBlock (extends MOTModulatedTransformerCrossBlock)
- [x] CrossViewFusion (agent tokens)
- [x] ShapeDecoder / LayoutDecoder

### Phase 4: Loss Functions
- [x] ShapeLoss (MSE)
- [x] RotationLoss (geodesic)
- [x] TranslationScaleLoss (L1/L2)
- [x] FusionLoss (combined)

### Phase 5: Training & Evaluation
- [ ] Full training loop
- [ ] Checkpoint management
- [ ] Metrics (shape MSE, rotation error, translation error)
- [ ] Logging (TensorBoard)

### Phase 6: Advanced Features
- [x] Full augmentation (world rotation, camera noise)
- [ ] Multi-GPU training (DDP)
- [ ] Visualization utilities

---

## Key Dependencies from sam3d_objects

| Component | Source | Usage |
|-----------|--------|-------|
| `MOTMultiHeadSelfAttention` | `sam3d_objects.model.backbone.tdfy_dit.modules.attention` | Base for multi-modal attention with stop-grad |
| `MOTModulatedTransformerCrossBlock` | `sam3d_objects.model.backbone.tdfy_dit.modules.transformer.modulated` | Base for MoT transformer blocks |
| `TimestepEmbedder` | `sam3d_objects.model.backbone.tdfy_dit.models.timestep_embedder` | Fourier embedding for camera poses |
| `LayerNorm32` | `sam3d_objects.model.backbone.tdfy_dit.modules.norm` | Stable layer norm |
| `FeedForwardNet` | `sam3d_objects.model.backbone.tdfy_dit.modules.transformer.blocks` | FFN in MoT blocks |
| `scaled_dot_product_attention` | `sam3d_objects.model.backbone.tdfy_dit.modules.attention.full_attn` | Efficient attention |
| `zero_module`, `modulate` | `sam3d_objects.model.backbone.tdfy_dit.modules.utils` | Initialization utilities |
| `Transform3d`, rotation utils | `pytorch3d.transforms` | Pose composition/decomposition |
| `PoseTargetConverter` | `sam3d_objects.data.dataset.tdfy.pose_target` | Pose target conventions |

---

## Key Dependencies from coach_pl

| Component | Source | Usage |
|-----------|--------|-------|
| `CfgNode` | `coach_pl.configuration.config` | Config loading with _BASE_ |
| `@configurable` | `coach_pl.configuration.configurable` | Decorator for cfg-based init |
| `MODULE_REGISTRY` | `coach_pl.module.build` | Lightning module registration |
| `build_module()` | `coach_pl.module.build` | Module factory |
| Trainer utilities | `coach_pl.tool.trainer` | PyTorch Lightning trainer setup |

---

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Architecture | MoT | Following SAM-3D Objects pattern |
| Camera Integration | Cross-attention conditioning | Like Image/Point Encoder in SAM-3D |
| Attention Mask | Stop grad for Layout→Shape | Decouples learning (sam3d_objects pattern) |
| Rotation | 6D continuous + geodesic loss | Continuous, proper SO(3) metric |
| Shape Fusion | Agent tokens (64) | Efficient, avoids O(N²) on 4096 |
| Pose Fusion | Confidence-weighted | Learns view reliability |
| Config System | coach_pl CfgNode | Consistent with codebase |
| Module Pattern | @configurable + Registry | Consistent with coach_pl |

---

## References

- SAM-3D Objects - MoT architecture with attention mask
- [Rotation Continuity (CVPR 2019)](https://arxiv.org/pdf/1812.07035) - 6D rotation
- [PyTorch3D](https://pytorch3d.readthedocs.io/) - Rotation utilities
- coach_pl framework - Configuration and training utilities

"""
FusionLossLatent: Loss function for Latent Model training.

Combines multiple latent-space loss components:
- Shape Loss: L1/L2/smooth_l1 on shape tokens
- Rotation Loss: Geodesic distance on SO(3)
- Translation Loss: L1/L2/smooth_l1 on translation vectors
- Scale Loss: L1/L2/smooth_l1 on scale vectors
- Trans Scale Loss: L1/L2 on translation magnitude
- Consistency Loss: Multi-view consistency regularization (optional)
"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from coach_pl.configuration import configurable
from coach_pl.criterion import CRITERION_REGISTRY

from .components import (
    ShapeLoss,
    RotationLoss,
    TranslationScaleLoss,
)


@CRITERION_REGISTRY.register()
class FusionLossLatent(nn.Module):
    """
    Loss function for Latent Model training.

    Supervises shape tokens and layout parameters with latent-space losses.

    Components:
    - Shape Loss: L1/L2/smooth_l1 on shape tokens
    - Rotation Loss: Geodesic distance on SO(3) for proper rotation metric
    - Translation Loss: L1/L2/smooth_l1 on translation vectors
    - Scale Loss: L1/L2/smooth_l1 on scale vectors
    - Trans Scale Loss: L1/L2 on translation magnitude
    - Consistency Loss: Multi-view consistency regularization (optional)

    The total loss is a weighted sum of all components.
    """

    @configurable
    def __init__(
        self,
        shape_weight: float = 1.0,
        rotation_weight: float = 0.5,
        translation_weight: float = 0.3,
        scale_weight: float = 0.2,
        trans_scale_weight: float = 0.2,
        consistency_weight: float = 0.1,
        shape_loss_type: str = "l2",
        rotation_loss_type: str = "geodesic",
        translation_loss_type: str = "l1",
        scale_loss_type: str = "l1",
        use_log_scale: bool = False,
        use_huber_shape: bool = False,
    ):
        """
        Initialize FusionLossLatent.

        Args:
            shape_weight: Weight for shape reconstruction loss
            rotation_weight: Weight for rotation loss
            translation_weight: Weight for translation loss
            scale_weight: Weight for scale loss
            trans_scale_weight: Weight for translation scale loss
            consistency_weight: Weight for multi-view consistency loss
            shape_loss_type: Type of shape loss ('l1', 'l2', 'smooth_l1', 'huber')
            rotation_loss_type: Type of rotation loss ('geodesic', 'mse', 'chordal')
            translation_loss_type: Type of translation loss ('l1', 'l2', 'smooth_l1')
            scale_loss_type: Type of scale loss ('l1', 'l2', 'smooth_l1')
            use_log_scale: If True, compute scale loss in log-space
            use_huber_shape: If True, use Huber loss for shape (more robust)
        """
        super().__init__()

        # Store weights
        self.shape_weight = shape_weight
        self.rotation_weight = rotation_weight
        self.translation_weight = translation_weight
        self.scale_weight = scale_weight
        self.trans_scale_weight = trans_scale_weight
        self.consistency_weight = consistency_weight

        # Store loss types
        self.shape_loss_type = shape_loss_type
        self.rotation_loss_type = rotation_loss_type
        self.translation_loss_type = translation_loss_type
        self.scale_loss_type = scale_loss_type

        # Shape loss
        self.shape_loss_fn = ShapeLoss(
            reduction="mean",
            use_huber=use_huber_shape or shape_loss_type == "huber",
        )

        # Rotation loss
        self.rotation_loss_fn = RotationLoss(
            loss_type=rotation_loss_type,
            reduction="mean",
        )

        # Translation and scale loss
        self.trans_scale_loss_fn = TranslationScaleLoss(
            translation_loss_type=translation_loss_type,
            scale_loss_type=scale_loss_type,
            use_log_scale=use_log_scale,
            reduction="mean",
        )

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Dict[str, Any]:
        """Extract parameters from config."""
        crit_cfg = getattr(cfg, "CRITERION", cfg)
        return {
            "shape_weight": crit_cfg.get("SHAPE_WEIGHT", 1.0),
            "rotation_weight": crit_cfg.get("ROTATION_WEIGHT", 0.5),
            "translation_weight": crit_cfg.get("TRANSLATION_WEIGHT", 0.3),
            "scale_weight": crit_cfg.get("SCALE_WEIGHT", 0.2),
            "trans_scale_weight": crit_cfg.get("TRANS_SCALE_WEIGHT", 0.2),
            "consistency_weight": crit_cfg.get("CONSISTENCY_WEIGHT", 0.1),
            "shape_loss_type": crit_cfg.get("SHAPE_LOSS_TYPE", "l2"),
            "rotation_loss_type": crit_cfg.get("ROTATION_LOSS_TYPE", "geodesic"),
            "translation_loss_type": crit_cfg.get("TRANSLATION_LOSS_TYPE", "l1"),
            "scale_loss_type": crit_cfg.get("SCALE_LOSS_TYPE", "l1"),
            "use_log_scale": crit_cfg.get("USE_LOG_SCALE", False),
            "use_huber_shape": crit_cfg.get("USE_HUBER_SHAPE", False),
        }

    def shape_loss(
        self,
        pred_shape: torch.Tensor,
        gt_shape: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute shape token reconstruction loss.

        Args:
            pred_shape: (B, N, C) predicted global shape tokens
            gt_shape: (B, N, C) ground truth shape tokens
            mask: Optional mask for valid tokens

        Returns:
            Scalar loss
        """
        if self.shape_loss_type == "l1":
            loss = F.l1_loss(pred_shape, gt_shape, reduction="none")
        elif self.shape_loss_type == "smooth_l1":
            loss = F.smooth_l1_loss(pred_shape, gt_shape, reduction="none")
        else:  # l2 or mse
            loss = F.mse_loss(pred_shape, gt_shape, reduction="none")

        if mask is not None:
            loss = loss * mask.unsqueeze(-1)
            return loss.sum() / (mask.sum() * pred_shape.shape[-1] + 1e-8)

        return loss.mean()

    def rotation_loss(
        self,
        pred_rot: torch.Tensor,
        gt_rot: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute rotation loss using geodesic distance on SO(3).

        Args:
            pred_rot: (B, 6) predicted 6D rotation
            gt_rot: (B, 6) ground truth 6D rotation
            mask: Optional mask for valid samples

        Returns:
            Scalar rotation loss (geodesic distance in radians)
        """
        return self.rotation_loss_fn(pred_rot, gt_rot, mask=mask)

    def translation_loss(
        self,
        pred_trans: torch.Tensor,
        gt_trans: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute translation loss.

        Args:
            pred_trans: (B, 3) predicted translation
            gt_trans: (B, 3) ground truth translation
            mask: Optional mask for valid samples

        Returns:
            Scalar loss
        """
        return self.trans_scale_loss_fn.translation_loss(pred_trans, gt_trans, mask=mask)

    def scale_loss(
        self,
        pred_scale: torch.Tensor,
        gt_scale: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute scale loss.

        Args:
            pred_scale: (B, 3) predicted scale
            gt_scale: (B, 3) ground truth scale
            mask: Optional mask for valid samples

        Returns:
            Scalar loss
        """
        return self.trans_scale_loss_fn.scale_loss(pred_scale, gt_scale, mask=mask)

    def consistency_loss(
        self,
        per_view_outputs: Dict[str, torch.Tensor],
        global_outputs: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute multi-view consistency loss.

        Encourages per-view predictions to agree after transformation to world space.

        Args:
            per_view_outputs: Per-view model predictions
            global_outputs: Global (fused) model predictions

        Returns:
            Scalar consistency loss
        """
        device = global_outputs.get(
            "global_shape",
            global_outputs.get(
                "global_rotation", torch.tensor(0.0, device="cpu")
            ),
        ).device

        loss = torch.tensor(0.0, device=device)

        # Shape consistency: variance of per-view shape predictions
        if "per_view_shape" in per_view_outputs:
            per_view_shape = per_view_outputs["per_view_shape"]  # (B, V, N, C)
            shape_var = per_view_shape.var(dim=1)  # Variance across views
            loss = loss + shape_var.mean()

        # Rotation consistency: variance of per-view rotations
        if "per_view_rotation" in per_view_outputs:
            per_view_rot = per_view_outputs["per_view_rotation"]  # (B, V, 6)
            rot_var = per_view_rot.var(dim=1)  # Variance across views
            loss = loss + rot_var.mean()

        return loss

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all loss components.

        Args:
            outputs: Model outputs dictionary containing:
                - global_shape: (B, N, C) predicted shape tokens
                - global_rotation: (B, 6) predicted 6D rotation
                - global_translation: (B, 3) predicted translation
                - global_scale: (B, 3) predicted scale
                - global_trans_scale: (B, 1) predicted translation magnitude (optional)
                - per_view_*: Per-view predictions for consistency loss (optional)
            batch: Input batch with ground truth labels:
                - gt_shape: (B, N, C) ground truth shape tokens
                - gt_rotation: (B, 6) ground truth 6D rotation
                - gt_translation: (B, 3) ground truth translation
                - gt_scale: (B, 3) ground truth scale
                - gt_trans_scale: (B, 1) ground truth translation magnitude (optional)

        Returns:
            Dictionary of loss components including 'total'
        """
        losses = {}

        # Determine device from outputs
        device = None
        for key in ["global_shape", "global_rotation", "global_translation"]:
            if key in outputs:
                device = outputs[key].device
                break
        if device is None:
            device = torch.device("cpu")

        # Shape loss
        if "global_shape" in outputs and "gt_shape" in batch:
            losses["shape"] = self.shape_loss(
                outputs["global_shape"], batch["gt_shape"]
            )
        else:
            losses["shape"] = torch.tensor(0.0, device=device)

        # Rotation loss
        if "global_rotation" in outputs and "gt_rotation" in batch:
            losses["rotation"] = self.rotation_loss(
                outputs["global_rotation"], batch["gt_rotation"]
            )
        else:
            losses["rotation"] = torch.tensor(0.0, device=device)

        # Translation loss
        if "global_translation" in outputs and "gt_translation" in batch:
            losses["translation"] = self.translation_loss(
                outputs["global_translation"], batch["gt_translation"]
            )
        else:
            losses["translation"] = torch.tensor(0.0, device=device)

        # Scale loss
        if "global_scale" in outputs and "gt_scale" in batch:
            losses["scale"] = self.scale_loss(
                outputs["global_scale"], batch["gt_scale"]
            )
        else:
            losses["scale"] = torch.tensor(0.0, device=device)

        # Translation scale loss (optional)
        if "global_trans_scale" in outputs and outputs["global_trans_scale"] is not None:
            if "gt_trans_scale" in batch:
                losses["trans_scale"] = self.trans_scale_loss_fn.trans_scale_loss(
                    outputs["global_trans_scale"], batch["gt_trans_scale"]
                )
            else:
                losses["trans_scale"] = torch.tensor(0.0, device=device)
        else:
            losses["trans_scale"] = torch.tensor(0.0, device=device)

        # Consistency loss (optional)
        has_per_view = any(k.startswith("per_view_") for k in outputs.keys())
        if has_per_view and self.consistency_weight > 0:
            per_view_outputs = {
                k: v for k, v in outputs.items() if k.startswith("per_view_")
            }
            global_outputs = {
                k: v for k, v in outputs.items() if k.startswith("global_")
            }
            losses["consistency"] = self.consistency_loss(per_view_outputs, global_outputs)
        else:
            losses["consistency"] = torch.tensor(0.0, device=device)

        # Compute weighted total loss
        losses["total"] = (
            self.shape_weight * losses["shape"]
            + self.rotation_weight * losses["rotation"]
            + self.translation_weight * losses["translation"]
            + self.scale_weight * losses["scale"]
            + self.trans_scale_weight * losses["trans_scale"]
            + self.consistency_weight * losses["consistency"]
        )

        return losses

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  shape_weight={self.shape_weight},\n"
            f"  rotation_weight={self.rotation_weight},\n"
            f"  translation_weight={self.translation_weight},\n"
            f"  scale_weight={self.scale_weight},\n"
            f"  trans_scale_weight={self.trans_scale_weight},\n"
            f"  consistency_weight={self.consistency_weight},\n"
            f"  shape_loss_type={self.shape_loss_type},\n"
            f"  rotation_loss_type={self.rotation_loss_type},\n"
            f"  translation_loss_type={self.translation_loss_type},\n"
            f"  scale_loss_type={self.scale_loss_type}\n"
            f")"
        )

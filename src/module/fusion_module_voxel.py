"""
FusionModuleVoxel: PyTorch Lightning module for Voxel Model training.

Trains MoTFusionModelVoxel with FusionLossVoxel for voxel-space supervision.
"""

from typing import Any, Dict

import pytorch_lightning as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig

from coach_pl.configuration import configurable
from coach_pl.model import build_model
from coach_pl.criterion import build_criterion
from coach_pl.module import MODULE_REGISTRY


@MODULE_REGISTRY.register()
class FusionModuleVoxel(pl.LightningModule):
    """
    PyTorch Lightning module for Voxel Model training.

    This module encapsulates:
    - MoTFusionModelVoxel: Neural network with voxel decoding and transform
    - FusionLossVoxel: Voxel-space loss function (IoU, CD)
    - Optimizer and scheduler configuration
    - Training, validation, and test step logic
    """

    @configurable
    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        criterion: nn.Module,
    ):
        """
        Initialize the FusionModuleVoxel.

        Args:
            cfg: Full configuration object
            model: The neural network model (MoTFusionModelVoxel)
            criterion: Loss function (FusionLossVoxel)
        """
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(cfg)
        self.model = model
        self.criterion = criterion

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Dict[str, Any]:
        """Build model and criterion from config."""
        return {
            "cfg": cfg,
            "model": build_model(cfg),
            "criterion": build_criterion(cfg),
        }

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            batch: Dictionary containing:
                - shape_tokens: (B, V, N, 8) per-view shape tokens
                - layout_tokens: (B, V, 13) per-view layout tokens
                - camera_poses: (B, V, 4, 4) camera-to-world matrices

        Returns:
            Dictionary containing:
                - global_shape: (B, N, 8) fused global shape tokens
                - global_rotation: (B, 6) global rotation (6D repr)
                - global_translation: (B, 3) global translation
                - global_scale: (B, 3) global scale
                - pred_voxel: (B, 1, 64, 64, 64) decoded voxel (canonical)
                - pred_voxel_transformed: (B, 1, 64, 64, 64) transformed voxel
        """
        return self.model(batch)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        """
        Training step.

        Args:
            batch: Input batch from dataloader
            batch_idx: Index of the batch

        Returns:
            Total loss for backpropagation
        """
        outputs = self.forward(batch)
        loss_dict = self.criterion(outputs, batch)

        # Log all loss components
        self.log_dict(
            {f"train/{k}": v for k, v in loss_dict.items()},
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return loss_dict["total"]

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        """
        Validation step.

        Args:
            batch: Input batch from dataloader
            batch_idx: Index of the batch

        Returns:
            Total validation loss
        """
        outputs = self.forward(batch)
        loss_dict = self.criterion(outputs, batch)

        # Log the monitor metric (without prefix for coach_pl compatibility)
        self.log("val_total", loss_dict["total"], prog_bar=True, sync_dist=True)

        # Log all loss components with prefix for tensorboard
        self.log_dict(
            {f"val/{k}": v for k, v in loss_dict.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
        )

        # Log IoU as a metric (higher is better)
        if "iou" in loss_dict:
            # IoU loss = 1 - IoU, so IoU = 1 - IoU_loss
            iou_value = 1.0 - loss_dict["iou"]
            self.log("val/iou_metric", iou_value, on_epoch=True, sync_dist=True)

        return loss_dict["total"]

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        """
        Test step.

        Args:
            batch: Input batch from dataloader
            batch_idx: Index of the batch

        Returns:
            Total test loss
        """
        outputs = self.forward(batch)
        loss_dict = self.criterion(outputs, batch)

        # Log all loss components
        self.log_dict(
            {f"test/{k}": v for k, v in loss_dict.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        # Log IoU as a metric
        if "iou" in loss_dict:
            iou_value = 1.0 - loss_dict["iou"]
            self.log("test/iou_metric", iou_value, on_epoch=True, sync_dist=True)

        return loss_dict["total"]

    def configure_optimizers(self) -> Dict[str, Any]:
        """
        Configure optimizers and learning rate schedulers.

        Note: Only trains backbone parameters, not frozen SS decoder.

        Returns:
            Dictionary with optimizer and lr_scheduler configurations
        """
        opt_cfg = self.cfg.TRAINING.OPTIMIZER
        sched_cfg = self.cfg.TRAINING.SCHEDULER

        # Get trainable parameters only (excludes frozen SS decoder)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        # Build optimizer
        optimizer_cls = getattr(torch.optim, opt_cfg.NAME)
        optimizer = optimizer_cls(
            trainable_params,
            lr=opt_cfg.LR,
            weight_decay=opt_cfg.get("WEIGHT_DECAY", 0.0),
            betas=tuple(opt_cfg.get("BETAS", [0.9, 0.999])),
        )

        # Build scheduler
        if sched_cfg.NAME == "warmup_cosine":
            from torch.optim.lr_scheduler import (
                CosineAnnealingLR,
                LinearLR,
                SequentialLR,
            )

            warmup_epochs = sched_cfg.WARMUP_EPOCHS
            total_epochs = self.cfg.TRAINING.MAX_EPOCHS
            min_lr = sched_cfg.get("MIN_LR", 1e-6)

            # Linear warmup
            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )

            # Cosine annealing
            cosine_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=total_epochs - warmup_epochs,
                eta_min=min_lr,
            )

            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_epochs],
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        elif sched_cfg.NAME == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR

            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=self.cfg.TRAINING.MAX_EPOCHS,
                eta_min=sched_cfg.get("MIN_LR", 1e-6),
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        elif sched_cfg.NAME == "step":
            from torch.optim.lr_scheduler import StepLR

            scheduler = StepLR(
                optimizer,
                step_size=sched_cfg.STEP_SIZE,
                gamma=sched_cfg.get("GAMMA", 0.1),
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        else:
            # No scheduler
            return {"optimizer": optimizer}

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Called before each optimizer step. Used for gradient clipping.
        """
        if self.cfg.TRAINING.get("GRADIENT_CLIP", None):
            self.clip_gradients(
                optimizer,
                gradient_clip_val=self.cfg.TRAINING.GRADIENT_CLIP,
                gradient_clip_algorithm="norm",
            )

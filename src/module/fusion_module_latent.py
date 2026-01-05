"""
FusionModuleLatent: PyTorch Lightning module for Latent Model training.

Trains MoTFusionModelLatent with FusionLossLatent for latent-space supervision.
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

from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
from pytorch_lightning.utilities.types import LRSchedulerTypeUnion
from coach_pl.utils.logging import setup_logger

logger = setup_logger(__name__, rank_zero_only=True)


@MODULE_REGISTRY.register()
class FusionModuleLatent(pl.LightningModule):
    """
    PyTorch Lightning module for Latent Model training.

    This module encapsulates:
    - MoTFusionModelLatent: The neural network for fusing multi-view inputs
    - FusionLossLatent: Latent-space loss function for shape and pose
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
        Initialize the FusionModuleLatent.

        Args:
            cfg: Full configuration object
            model: The neural network model (MoTFusionModelLatent)
            criterion: Loss function (FusionLossLatent)
        """
        super().__init__()
        self.cfg = cfg
        
        self.base_lr = cfg.TRAINING.OPTIMIZER.BASE_LR
        self.optimizer_name = cfg.TRAINING.OPTIMIZER.NAME
        self.optimizer_params = {
            k.lower(): v
            for k, v in cfg.TRAINING.OPTIMIZER.PARAMS.items()
        }

        self.step_on_epochs = cfg.TRAINING.SCHEDULER.STEP_ON_EPOCHS
        self.scheduler_name = cfg.TRAINING.SCHEDULER.NAME
        self.scheduler_params = {
            k.lower(): v
            for k, v in cfg.TRAINING.SCHEDULER.PARAMS.items()
        }
        self.scheduler_params["num_epochs"] = cfg.TRAINER.MAX_EPOCHS
        
        self.batch_size = getattr(cfg.DATAMODULE, "BATCH_SIZE", cfg.DATAMODULE.DATALOADER.TRAIN.BATCH_SIZE)
        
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
        
        
        self.log("train/param_norm_shape_mapping", self.parameter_norm(self.model.shape_mapping), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        self.log("train/grad_norm_shape_mapping", self.gradient_norm(self.model.shape_mapping), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
            
        self.log("train/param_norm_layout_mapping", self.parameter_norm(self.model.layout_mapping), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        self.log("train/grad_norm_layout_mapping", self.gradient_norm(self.model.layout_mapping), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        
        self.log("train/param_norm_camera_encoder", self.parameter_norm(self.model.camera_encoder), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        self.log("train/grad_norm_camera_encoder", self.gradient_norm(self.model.camera_encoder), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)

        if hasattr(self.model, "view_pos_emb"):
            self.log("train/param_norm_view_pos_emb", self.parameter_norm(self.model.view_pos_emb), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
            self.log("train/grad_norm_view_pos_emb", self.gradient_norm(self.model.view_pos_emb), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)

        self.log("train/param_norm_blocks", self.parameter_norm(self.model.blocks), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        self.log("train/grad_norm_blocks", self.gradient_norm(self.model.blocks), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        
        self.log("train/param_norm_cross_view_fusion", self.parameter_norm(self.model.cross_view_fusion), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        self.log("train/grad_norm_cross_view_fusion", self.gradient_norm(self.model.cross_view_fusion), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        
        self.log("train/param_norm_shape_decoder", self.parameter_norm(self.model.shape_decoder), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        self.log("train/grad_norm_shape_decoder", self.gradient_norm(self.model.shape_decoder), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        
        self.log("train/param_norm_layout_decoder", self.parameter_norm(self.model.layout_decoder), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)
        self.log("train/grad_norm_layout_decoder", self.gradient_norm(self.model.layout_decoder), prog_bar=False, logger=True, sync_dist=False, rank_zero_only=True)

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

        return loss_dict["total"]

    def configure_optimizers(self) -> Any:
        from pytorch_lightning.strategies import (
            DDPStrategy,
            DeepSpeedStrategy,
            SingleDeviceStrategy,
        )

        if isinstance(self.trainer.strategy, DDPStrategy):
            scale = self.trainer.accumulate_grad_batches * self.trainer.world_size
        elif isinstance(self.trainer.strategy, (DeepSpeedStrategy, SingleDeviceStrategy)):
            scale = self.trainer.accumulate_grad_batches
        else:
            raise NotImplementedError()

        total_batch_size = self.batch_size * self.trainer.accumulate_grad_batches * self.trainer.world_size
        logger.info(
            f"Total training batch size ({total_batch_size}) = single batch size ({self.batch_size}) * accumulate ({self.trainer.accumulate_grad_batches}) * world size ({self.trainer.world_size})"
        )

        lr = self.base_lr * total_batch_size / self.trainer.world_size
        logger.info(f"Learning rate ({lr:0.6g}) = base_lr ({self.base_lr:0.6g}) * total_batch_size ({total_batch_size}) / world_size ({self.trainer.world_size})")

        optimizer = create_optimizer_v2(
            model_or_params=self.model,
            opt=self.optimizer_name,
            lr=lr,
            **self.optimizer_params,
        )
        
        logger.info(f"{self.trainer.estimated_stepping_batches // self.scheduler_params['num_epochs'] = }")

        scheduler, _ = create_scheduler_v2(
            optimizer=optimizer,
            sched=self.scheduler_name,
            step_on_epochs=self.step_on_epochs,
            updates_per_epoch=self.trainer.estimated_stepping_batches // self.scheduler_params['num_epochs'],
            **self.scheduler_params,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch" if self.step_on_epochs else "step",
                "frequency": 1,
            }
        }
        
    def lr_scheduler_step(self, scheduler: LRSchedulerTypeUnion, metric: Any | None) -> None:
        if self.step_on_epochs:
            scheduler.step(self.current_epoch, metric)
        else:
            scheduler.step_update(self.global_step, metric)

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

    @torch.no_grad()
    def gradient_norm(self, module):
        parameters = [
            p.grad.norm(p=2) ** 2
            for p in module.parameters()
            if p.requires_grad and p.grad is not None
        ]
        if len(parameters) == 0:
            return torch.tensor(
                0.0, device="cuda" if torch.cuda.is_available() else "cpu"
            )
        norm = torch.stack(parameters).sum().sqrt()
        return norm

    @torch.no_grad()
    def parameter_norm(self, module):
        parameters = [p.norm(p=2) ** 2 for p in module.parameters() if p.requires_grad]
        if len(parameters) == 0:
            return torch.tensor(
                0.0, device="cuda" if torch.cuda.is_available() else "cpu"
            )
        norm = torch.stack(parameters).sum().sqrt()
        return norm

    def find_unused_parameters(self):
        """
        Find parameters that don't receive gradients after a forward+backward pass.
        Call this after loss.backward() to detect unused parameters.
        """
        unused = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if param.grad is None:
                    unused.append(name)
        return unused

    def on_after_backward(self):
        """Called after loss.backward() - use to detect unused parameters."""
        if self.global_step == 0:  # Only check on first step
            unused = self.find_unused_parameters()
            if unused:
                logger.warning(f"Found {len(unused)} unused parameters:")
                for name in unused:
                    logger.warning(f"  - {name}")
            else:
                logger.info("All parameters are used in the loss computation.")
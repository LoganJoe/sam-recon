"""
SparseStructureVAEModule: PyTorch Lightning module for Sparse Structure VAE training.

Trains SparseStructureVAEFinetune model with:
- Reconstruction loss (BCE/L1/Dice)
- KL divergence with beta warmup
- Cycle consistency loss
- Latent adapter regularization
"""

from typing import Any, Dict

import io
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pytorch_lightning.utilities.types import LRSchedulerTypeUnion
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
from coach_pl.configuration import configurable
from coach_pl.model import build_model
from coach_pl.criterion import build_criterion
from coach_pl.module import MODULE_REGISTRY

from coach_pl.utils.logging import setup_logger

logger = setup_logger(__name__, rank_zero_only=True)


def render_voxel_comparison(target: torch.Tensor, output: torch.Tensor, num_slices: int = 8) -> torch.Tensor:
    """
    Render target and output voxels side-by-side for comparison.

    Args:
        target: (1, R, R, R) target voxel grid
        output: (1, R, R, R) output/reconstructed voxel grid
        num_slices: Number of slices to visualize

    Returns:
        (3, H, W) image tensor for TensorBoard logging
    """
    target_vol = target.squeeze(0) if target.dim() == 4 else target
    output_vol = output.squeeze(0) if output.dim() == 4 else output

    target_np = target_vol.float().detach().cpu().numpy()
    output_np = output_vol.float().detach().cpu().numpy()

    R = target_np.shape[0]
    slice_indices = np.linspace(0, R - 1, num_slices, dtype=int)

    fig, axes = plt.subplots(2, num_slices, figsize=(num_slices * 1.5, 3))

    for i, idx in enumerate(slice_indices):
        axes[0, i].imshow(target_np[idx], cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'z={idx}', fontsize=8)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel('Target', fontsize=10)

        axes[1, i].imshow(output_np[idx], cmap='gray', vmin=0, vmax=1)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel('Output', fontsize=10)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf).convert('RGB')
    img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    buf.close()

    return img_tensor


@MODULE_REGISTRY.register()
class SparseStructureVAEModule(pl.LightningModule):
    """
    PyTorch Lightning module for Sparse Structure VAE finetuning.

    This module encapsulates:
    - SparseStructureVAEFinetune: VAE model with frozen decoder and latent adapter
    - SparseStructureVAELoss: Reconstruction + KL + Cycle + Adapter regularization
    - Optimizer and scheduler configuration
    - Beta warmup schedule for KL loss
    """

    @configurable
    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        criterion: nn.Module,
    ):
        """
        Initialize the module.

        Args:
            cfg: Full configuration object
            model: The neural network model (SparseStructureVAEFinetune)
            criterion: Loss function (SparseStructureVAELoss)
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
                - ss: (B, 1, R, R, R) input voxel grid

        Returns:
            Dictionary containing:
                - logits: (B, 1, R, R, R) reconstruction logits
                - recon: (B, 1, R, R, R) reconstruction
                - z: (B, C, D, H, W) latent code (after adapter)
                - z_raw: (B, C, D, H, W) raw latent code (before adapter)
                - mean: (B, C, D, H, W) latent mean
                - logvar: (B, C, D, H, W) latent log variance
        """
        return self.model(batch)

    def on_train_epoch_start(self) -> None:
        """Update criterion's current epoch for beta warmup."""
        self.criterion.current_epoch = self.current_epoch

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

        # Pass model reference for cycle loss and adapter regularization
        loss_dict = self.criterion(outputs, batch, model=self.model)

        # Log all loss components
        self.log_dict(
            {f"train/{k}": v for k, v in loss_dict.items()},
            on_step=True,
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
        # No cycle loss during validation (model=None)
        loss_dict = self.criterion(outputs, batch, model=None)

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

        # Log voxel visualization for the first batch of each validation epoch
        if batch_idx == 0:
            target = batch["ss"][0]  # First sample in batch: (1, R, R, R)
            output = outputs["recon"][0]  # (1, R, R, R)

            # Render comparison image
            vis_img = render_voxel_comparison(target, output, num_slices=8)

            # Log to TensorBoard
            tensorboard = self.logger.experiment if self.logger else None  # type: ignore[union-attr]
            if tensorboard is not None and hasattr(tensorboard, 'add_image'):
                tensorboard.add_image(
                    "val/voxel_comparison",
                    vis_img,
                    global_step=self.current_epoch,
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
        loss_dict = self.criterion(outputs, batch, model=None)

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
    def on_validation_epoch_end(self) -> None:
        """
        Called at the end of validation epoch.
        Log sample reconstructions and adapter stats for visualization.
        """
        # Skip visualization in fast_dev_run mode
        if self.trainer.fast_dev_run:
            return

        # Log adapter scale/bias stats if adapter is used
        if hasattr(self.model, 'latent_adapter') and self.model.latent_adapter is not None:
            adapter = self.model.latent_adapter
            self.log("adapter/scale_mean", adapter.scale.mean(), prog_bar=False, sync_dist=True)
            self.log("adapter/scale_std", adapter.scale.std(), prog_bar=False, sync_dist=True)
            self.log("adapter/bias_mean", adapter.bias.mean(), prog_bar=False, sync_dist=True)
            self.log("adapter/bias_std", adapter.bias.std(), prog_bar=False, sync_dist=True)

        # Log some sample reconstructions every N epochs
        if self.current_epoch % 10 == 0:
            # Get a sample from validation dataloader
            val_loader = self.trainer.val_dataloaders
            if val_loader is not None:
                batch = next(iter(val_loader))
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                outputs = self.model(batch, sample_posterior=False)

                # Compute IoU for this sample
                pred = (outputs["recon"] > 0.5).float()
                target = batch["ss"]
                intersection = (pred * target).sum()
                union = ((pred + target) > 0).float().sum()
                iou = intersection / (union + 1e-6)

                self.log("val/sample_iou", iou, sync_dist=True)

                # Log latent statistics
                self.log("val/z_mean", outputs["z"].mean(), prog_bar=False, sync_dist=True)
                self.log("val/z_std", outputs["z"].std(), prog_bar=False, sync_dist=True)
                self.log("val/z_raw_mean", outputs["z_raw"].mean(), prog_bar=False, sync_dist=True)
                self.log("val/z_raw_std", outputs["z_raw"].std(), prog_bar=False, sync_dist=True)
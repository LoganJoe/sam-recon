"""
MultiViewDataModule: PyTorch Lightning DataModule for multi-view fusion training.

Extends coach_pl's BaseDataModule with multi-view specific configurations.
"""

from typing import Optional

from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning.trainer.states import RunningStage
from torch.utils.data import DataLoader

from coach_pl.datamodule import BaseDataModule, build_dataset


class MultiViewDataModule(BaseDataModule):
    """
    DataModule for multi-view fusion training.

    Handles data loading for training, validation, and testing stages.
    Supports variable number of views and different view selection strategies.

    Configuration via DATAMODULE section:
        - DATA_ROOT: Path to dataset root
        - NUM_VIEWS: Number of views per sample
        - VIEW_SELECTION: "random" or "uniform"
        - TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT: Data split ratios
        - DATALOADER: DataLoader configuration (batch size, workers, etc.)
    """

    def __init__(self, cfg: DictConfig) -> None:
        """
        Initialize the DataModule.

        Args:
            cfg: Full configuration with DATAMODULE section
        """
        super().__init__(cfg)

        # Store multi-view specific config
        self.num_views = cfg.DATAMODULE.NUM_VIEWS
        self.view_selection = cfg.DATAMODULE.VIEW_SELECTION

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Setup datasets for each stage.

        Args:
            stage: "fit", "validate", "test", or "predict"
        """
        if stage == "fit" or stage is None:
            self._setup_stage(RunningStage.TRAINING)
            self._setup_stage(RunningStage.VALIDATING)

        if stage == "validate":
            self._setup_stage(RunningStage.VALIDATING)

        if stage in ("test", "predict"):
            self._setup_stage(RunningStage.TESTING)

    def _setup_stage(self, stage: RunningStage) -> None:
        """
        Setup dataset for a specific stage.

        Args:
            stage: The running stage (TRAINING, VALIDATING, TESTING)
        """
        prefix = stage.dataloader_prefix
        dataset = build_dataset(self.cfg, stage)
        setattr(self, f"{prefix}_dataset", dataset)

        # Log dataset info
        dataset_size = len(dataset)
        print(f"[{stage.name}] Dataset size: {dataset_size}, Views per sample: {self.num_views}")

    def train_dataloader(self) -> DataLoader:
        """Create training DataLoader."""
        cfg = self.cfg.DATAMODULE.DATALOADER
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=cfg.TRAIN.BATCH_SIZE,
            shuffle=cfg.TRAIN.SHUFFLE,
            num_workers=cfg.TRAIN.NUM_WORKERS,
            collate_fn=self.train_dataset.collate_fn,
            pin_memory=cfg.PIN_MEMORY,
            drop_last=cfg.DROP_LAST,
            persistent_workers=cfg.PERSISTENT_WORKERS and cfg.TRAIN.NUM_WORKERS > 0,
        )

    def val_dataloader(self) -> DataLoader:
        """Create validation DataLoader."""
        cfg = self.cfg.DATAMODULE.DATALOADER
        batch_size = cfg.VAL.BATCH_SIZE if cfg.VAL.BATCH_SIZE > 0 else cfg.TRAIN.BATCH_SIZE
        num_workers = cfg.VAL.NUM_WORKERS if cfg.VAL.NUM_WORKERS > 0 else cfg.TRAIN.NUM_WORKERS

        return DataLoader(
            dataset=self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=self.val_dataset.collate_fn,
            pin_memory=cfg.PIN_MEMORY,
            drop_last=False,
            persistent_workers=cfg.PERSISTENT_WORKERS and num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        """Create test DataLoader."""
        cfg = self.cfg.DATAMODULE.DATALOADER
        batch_size = cfg.TEST.BATCH_SIZE if cfg.TEST.BATCH_SIZE > 0 else cfg.TRAIN.BATCH_SIZE
        num_workers = cfg.TEST.NUM_WORKERS if cfg.TEST.NUM_WORKERS > 0 else cfg.TRAIN.NUM_WORKERS

        return DataLoader(
            dataset=self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=self.test_dataset.collate_fn,
            pin_memory=cfg.PIN_MEMORY,
            drop_last=False,
            persistent_workers=cfg.PERSISTENT_WORKERS and num_workers > 0,
        )

    def predict_dataloader(self) -> DataLoader:
        """Create prediction DataLoader (same as test)."""
        return self.test_dataloader()

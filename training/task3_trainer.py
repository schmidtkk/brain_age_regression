"""
Task 3 Trainer - Simplified Training Pipeline

This module implements a simplified PyTorch Lightning trainer for Task 3 (Brain Age Regression)
that integrates all the refactored components into a working training pipeline.

Key Features:
- Hard-coded T1/T2 dual-modality fusion model
- Integrated k-fold cross-validation
- Aligned TTA for validation
- Simplified configuration management
- Comprehensive logging and monitoring
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from pathlib import Path

# Import Task 3 components
import sys
import os
# Add project root to path
project_root = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.append(project_root)
from task3.config import get_task3_config, get_task3_hyperparams
from task3.models import create_task3_fusion_model
from task3.data import create_task3_datamodule
from task3.utils import create_task3_tta_manager


class Task3Trainer(L.LightningModule):
    """
    Task 3 Trainer for brain age regression with dual-modality T1/T2 support.
    
    Integrates all refactored components into a simplified training pipeline
    with hard-coded architecture and configuration.
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        fold_index: int = 0,
        **kwargs
    ):
        """
        Initialize Task 3 Trainer.
        
        Args:
            config: Optional configuration override
            fold_index: Current fold index for k-fold validation
            **kwargs: Additional arguments
        """
        super().__init__()
        
        # Load configuration
        default_config = get_task3_config()
        if config is not None:
            # Merge custom config with defaults
            self.config = {**default_config, **config}
        else:
            self.config = default_config
        self.hyperparams = get_task3_hyperparams()
        
        # Store fold information
        self.fold_index = fold_index
        
        # Initialize model
        self.model = create_task3_fusion_model()
        
        # Initialize TTA manager
        self.tta_manager = create_task3_tta_manager(
            patch_size=tuple(self.config["patch_size"]),
            tta_enabled=self.config.get("tta_enabled", True),
            tta_views=self.config.get("tta_views", 4),
            tta_offsets=self.config.get("tta_offsets", 2),
            tta_offset_frac=self.config.get("tta_offset_frac", 0.2)
        )
        
        # Initialize metrics
        self._init_metrics()
        
        # Save hyperparameters for logging
        self.save_hyperparameters(ignore=['config', 'model'])
        
        print(f"✅ Task3Trainer initialized:")
        print(f"   Fold index: {fold_index}")
        print(f"   Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"   TTA enabled: {self.tta_manager.tta_enabled}")
    
    def _init_metrics(self):
        """Initialize training and validation metrics."""
        # Training metrics
        self.train_mae = nn.L1Loss()
        self.train_mse = nn.MSELoss()
        
        # Validation metrics
        self.val_mae = nn.L1Loss()
        self.val_mse = nn.MSELoss()
        
        # Age normalization parameters
        self.age_mean = self.config.get("age_mean", 61.87)
        self.age_std = self.config.get("age_std", 15.09)
        self.age_normalization = self.config.get("age_normalization", True)
    
    def forward(self, t1_input: torch.Tensor, t2_input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            t1_input: T1 modality input tensor
            t2_input: T2 modality input tensor
            
        Returns:
            Age prediction tensor
        """
        return self.model(t1_input, t2_input)
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """
        Training step.
        
        Args:
            batch: Input batch containing T1, T2, and labels
            batch_idx: Batch index
            
        Returns:
            Dictionary with loss and metrics
        """
        # Extract inputs and targets
        t1_input = batch["t1"]
        t2_input = batch["t2"]
        targets = batch["label"].squeeze()
        
        # Forward pass
        predictions = self.forward(t1_input, t2_input)
        
        # Denormalize predictions if needed
        if self.age_normalization:
            predictions = predictions * self.age_std + self.age_mean
            targets = targets * self.age_std + self.age_mean
        
        # Compute loss
        mae_loss = self.train_mae(predictions, targets)
        mse_loss = self.train_mse(predictions, targets)
        
        # Use MAE as primary loss for brain age regression
        loss = mae_loss
        
        # Log metrics
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/mae", mae_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/mse", mse_loss, on_step=True, on_epoch=True)
        
        # Log age statistics
        self.log("train/pred_mean", predictions.mean(), on_step=True, on_epoch=True)
        self.log("train/target_mean", targets.mean(), on_step=True, on_epoch=True)
        
        return {
            "loss": loss,
            "mae": mae_loss,
            "mse": mse_loss,
            "predictions": predictions,
            "targets": targets
        }
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """
        Validation step with optional TTA.
        
        Args:
            batch: Input batch containing T1, T2, and labels
            batch_idx: Batch index
            
        Returns:
            Dictionary with validation metrics
        """
        # Extract inputs and targets
        t1_input = batch["t1"]
        t2_input = batch["t2"]
        targets = batch["label"].squeeze()
        
        # Apply TTA if enabled
        if self.tta_manager.tta_enabled:
            predictions = self.tta_manager.apply_tta(
                self.model, t1_input, t2_input, device=self.device
            )
        else:
            # Direct prediction without TTA
            with torch.no_grad():
                predictions = self.forward(t1_input, t2_input)
        
        # Denormalize predictions if needed
        if self.age_normalization:
            predictions = predictions * self.age_std + self.age_mean
            targets = targets * self.age_std + self.age_mean
        
        # Compute metrics
        mae_loss = self.val_mae(predictions, targets)
        mse_loss = self.val_mse(predictions, targets)
        
        # Log metrics
        self.log("val/mae", mae_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("val/mse", mse_loss, on_step=True, on_epoch=True)
        
        # Log age statistics
        self.log("val/pred_mean", predictions.mean(), on_step=True, on_epoch=True)
        self.log("val/target_mean", targets.mean(), on_step=True, on_epoch=True)
        
        return {
            "mae": mae_loss,
            "mse": mse_loss,
            "predictions": predictions,
            "targets": targets
        }
    
    def configure_optimizers(self):
        """Configure optimizers and learning rate schedulers."""
        # Get hyperparameters
        lr = self.hyperparams["TRAINING_HYPERPARAMS"]["learning_rate"]
        weight_decay = self.hyperparams["TRAINING_HYPERPARAMS"]["weight_decay"]
        
        # Create optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Create learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/mae",
                "frequency": 1
            }
        }
    
    def on_train_start(self):
        """Called when training starts."""
        print(f"🚀 Starting Task 3 training (Fold {self.fold_index + 1})")
        print(f"   Model: {self.model.__class__.__name__}")
        print(f"   Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"   TTA: {'Enabled' if self.tta_manager.tta_enabled else 'Disabled'}")
    
    def on_train_end(self):
        """Called when training ends."""
        print(f"✅ Task 3 training completed (Fold {self.fold_index + 1})")
    
    def on_validation_start(self):
        """Called when validation starts."""
        if self.tta_manager.tta_enabled:
            print(f"🔍 Starting validation with TTA ({self.tta_manager.get_tta_info()['total_augmentations']} augmentations)")
    
    def on_validation_end(self):
        """Called when validation ends."""
        # Log final validation metrics
        val_mae = self.trainer.callback_metrics.get("val/mae", torch.tensor(0.0))
        print(f"📊 Validation completed - MAE: {val_mae:.2f} years")


def create_task3_trainer(
    fold_index: int = 0,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Task3Trainer:
    """
    Factory function to create a Task 3 Trainer.
    
    Args:
        fold_index: Current fold index for k-fold validation
        config: Optional configuration override
        **kwargs: Additional arguments passed to Task3Trainer
        
    Returns:
        Initialized Task3Trainer
    """
    return Task3Trainer(
        fold_index=fold_index,
        config=config,
        **kwargs
    )


def create_task3_callbacks(
    config: Optional[Dict[str, Any]] = None
) -> List[L.Callback]:
    """
    Create Task 3 specific callbacks.
    
    Args:
        config: Optional configuration override
        
    Returns:
        List of callbacks
    """
    config = config or get_task3_config()
    hyperparams = get_task3_hyperparams()
    
    callbacks = []
    
    # Model checkpointing
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.get("checkpoint_dir", "checkpoints"),
        filename=f"task3_fold_{{fold}}_epoch_{{epoch:02d}}_mae_{{val/mae:.3f}}",
        monitor="val/mae",
        mode="min",
        save_top_k=config.get("save_top_k", 3),
        save_last=True,
        verbose=True
    )
    callbacks.append(checkpoint_callback)
    
    # Early stopping
    if config.get("early_stopping", True):
        early_stopping = EarlyStopping(
            monitor="val/mae",
            mode="min",
            patience=config.get("early_stopping_patience", 15),
            min_delta=config.get("early_stopping_min_delta", 0.001),
            verbose=True
        )
        callbacks.append(early_stopping)
    
    # Learning rate monitoring
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    callbacks.append(lr_monitor)
    
    return callbacks


def create_task3_logger(
    config: Optional[Dict[str, Any]] = None,
    fold_index: int = 0
) -> TensorBoardLogger:
    """
    Create Task 3 specific logger.
    
    Args:
        config: Optional configuration override
        fold_index: Current fold index
        
    Returns:
        TensorBoard logger
    """
    config = config or get_task3_config()
    
    log_dir = config.get("log_dir", "logs")
    experiment_name = f"task3_fold_{fold_index + 1}"
    
    logger = TensorBoardLogger(
        save_dir=log_dir,
        name=experiment_name,
        version=None  # Auto-increment version
    )
    
    return logger


if __name__ == "__main__":
    # Test trainer creation and basic functionality
    try:
        print("🧠 Testing Task 3 Trainer...")
        
        # Test trainer creation
        trainer = create_task3_trainer(fold_index=0)
        
        print(f"✅ Trainer created successfully")
        print(f"   Model type: {type(trainer.model).__name__}")
        print(f"   TTA enabled: {trainer.tta_manager.tta_enabled}")
        
        # Test callbacks creation
        callbacks = create_task3_callbacks()
        print(f"✅ Callbacks created: {len(callbacks)} callbacks")
        
        # Test logger creation
        logger = create_task3_logger(fold_index=0)
        print(f"✅ Logger created: {logger.name}")
        
        print("\n🎉 Task 3 Trainer test completed successfully!")
        
    except Exception as e:
        print(f"❌ Task 3 Trainer test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

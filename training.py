"""
Task 3 Training - Compact 5-Fold CV Training

Consolidated training module for Task 3 (Brain Age Regression) with 5-fold cross-validation.
Supports both training and validation with comprehensive logging and metrics.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor, Callback
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.utilities import rank_zero_only
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import numpy as np
from pathlib import Path
from contextlib import contextmanager

# Import validation utilities
from config_validator import ConfigValidator

logger = logging.getLogger(__name__)


@contextmanager
def fold_specific_logging(log_file_path: Path, logger_instance: logging.Logger):
    """
    Context manager to ensure logging is isolated to a specific fold's log file.
    
    This prevents the issue where subsequent folds write to all previous fold log files
    by properly managing file handlers.
    
    Args:
        log_file_path: Path to the fold-specific log file
        logger_instance: Logger instance to configure
    """
    # Store original handlers to restore later
    original_handlers = logger_instance.handlers.copy()
    
    # Remove all existing file handlers to prevent cross-fold logging
    file_handlers_to_remove = []
    for handler in logger_instance.handlers[:]:
        if isinstance(handler, logging.FileHandler):
            file_handlers_to_remove.append(handler)
            logger_instance.removeHandler(handler)
            handler.close()
    
    # Create new file handler for this fold
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger_instance.addHandler(file_handler)
    
    try:
        yield file_handler
    finally:
        # Clean up: remove this fold's file handler
        logger_instance.removeHandler(file_handler)
        file_handler.close()
        
        # Restore only non-FileHandler original handlers (console handlers, etc.)
        for handler in original_handlers:
            if not isinstance(handler, logging.FileHandler):
                if handler not in logger_instance.handlers:
                    logger_instance.addHandler(handler)

def safe_get_metric(metrics_dict: Dict[str, Any], key: str, 
                   context: str = "metrics", warn_missing: bool = True) -> float:
    """
    Safely get metric value with validation and logging.
    
    Args:
        metrics_dict: Dictionary containing metrics
        key: Metric key to retrieve
        context: Context for logging (e.g., "callback_metrics", "validation_metrics")
        warn_missing: Whether to log warning if metric is missing
        
    Returns:
        Metric value as float, or 0.0 if missing
    """
    if key not in metrics_dict:
        if warn_missing:
            available_keys = list(metrics_dict.keys())
            logger.warning(f"Metric '{key}' not found in {context}. Available: {available_keys}")
        return 0.0
    
    value = metrics_dict[key]
    
    # Convert tensor to scalar if needed
    if hasattr(value, 'item'):
        return float(value.item())
    elif isinstance(value, (int, float)):
        return float(value)
    else:
        logger.warning(f"Metric '{key}' has unexpected type {type(value)}: {value}")
        return 0.0
import numpy as np
from pathlib import Path
from sklearn.model_selection import KFold
import json
import logging

from task3_config import get_task3_config, get_training_hyperparams, normalize_age
from preprocessing import Task3Dataset, create_data_loader, create_data_loader_with_pipeline
from model import create_task3_fusion_model, create_model_with_pretrained_weights

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WarmupCosineLinearScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Custom learning rate scheduler with warmup, cosine annealing, and linear decay.
    Supports different learning rates for encoder and head parameters.
    """

    def __init__(
        self,
        optimizer,
        warmup_epochs: int = 5,
        warmup_start_lr: float = 1e-7,
        max_epochs: int = 100,
        min_lr: float = 1e-6,
        final_min_lr: float = 1e-7,
        cosine_epochs: int = 70,
        linear_epochs: int = 25,
        last_epoch: int = -1
    ):
        self.warmup_epochs = warmup_epochs
        self.warmup_start_lr = warmup_start_lr
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        self.final_min_lr = final_min_lr
        self.cosine_epochs = cosine_epochs
        self.linear_epochs = linear_epochs

        super().__init__(optimizer, last_epoch)
        
    def get_lr(self) -> List[float]:
        """Calculate learning rates for the current epoch."""
        return [self._get_lr(base_lr, self.last_epoch) for base_lr in self.base_lrs]

    def _get_lr(self, base_lr: float, epoch: int) -> float:
        """Calculate learning rate for a given epoch."""
        if epoch < self.warmup_epochs:
            # Warmup phase: linear increase from warmup_start_lr to base_lr
            lr = self.warmup_start_lr + (base_lr - self.warmup_start_lr) * epoch / self.warmup_epochs
        elif epoch < self.warmup_epochs + self.cosine_epochs:
            # Cosine annealing phase
            cosine_epoch = epoch - self.warmup_epochs
            cos_progress = cosine_epoch / self.cosine_epochs
            lr = self.min_lr + (base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * cos_progress))
        else:
            # Linear decay phase
            linear_epoch = epoch - self.warmup_epochs - self.cosine_epochs
            linear_progress = linear_epoch / self.linear_epochs
            lr = self.min_lr + (self.final_min_lr - self.min_lr) * linear_progress
            lr = max(lr, self.final_min_lr)

        return lr


class TrainingMonitorCallback(Callback):
    """Custom callback for detailed training monitoring with required logging format."""

    def __init__(self, log_every_n_epochs: int = 1):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
        self.epoch_losses = []
        self.best_train_loss = float('inf')
        self.best_val_mae = float('inf')

    @rank_zero_only
    def on_train_epoch_end(self, trainer, pl_module):
        """Log detailed training metrics at epoch end."""
        metrics = trainer.callback_metrics

        # Extract training metrics
        train_loss = metrics.get('train/loss', 0)
        train_mae = metrics.get('train/mae', 0)
        train_rmse = metrics.get('train/rmse', 0)

        # Track best training loss
        if train_loss < self.best_train_loss:
            self.best_train_loss = train_loss
            logger.info(f"New best training loss: {train_loss:.4f}")

        logger.info(
            f"Epoch {trainer.current_epoch} Training Summary:\n"
            f"   train/loss: {train_loss:.4f}, train/mae: {train_mae:.4f}, train/rmse: {train_rmse:.4f}"
        )

        # Log age normalization info
        if hasattr(pl_module, 'age_mean') and hasattr(pl_module, 'age_std'):
            logger.info(
                f"   Age Normalization: μ={pl_module.age_mean:.2f}, σ={pl_module.age_std:.2f}\n"
                f"   Expected Age Range: [{pl_module.age_mean-3*pl_module.age_std:.1f}, "
                f"{pl_module.age_mean+3*pl_module.age_std:.1f}] years"
            )

    @rank_zero_only
    def on_validation_epoch_end(self, trainer, pl_module):
        """Log detailed validation metrics."""
        metrics = trainer.callback_metrics

        # Extract validation metrics
        val_loss = metrics.get('val/loss', 0)
        val_mae = metrics.get('val/mae', 0)
        val_rmse = metrics.get('val/rmse', 0)

        # Track best validation MAE
        if val_mae < self.best_val_mae:
            self.best_val_mae = val_mae
            logger.info(f"New best validation MAE: {val_mae:.4f}")

        logger.info(
            f"Epoch {trainer.current_epoch} Validation Summary:\n"
            f"   val/loss: {val_loss:.4f}, val/mae: {val_mae:.4f}, val/rmse: {val_rmse:.4f}\n"
            f"   Age Scale: MAE = {val_mae:.1f} years, RMSE = {val_rmse:.1f} years"
        )



    @rank_zero_only
    def on_train_start(self, trainer, pl_module):
        """Log training setup information."""
        logger.info("Training started!")
        logger.info(f"   Model: {pl_module.__class__.__name__}")
        logger.info(f"   Parameters: {sum(p.numel() for p in pl_module.parameters()):,}")

        # Log optimizer info
        if trainer.optimizers:
            optimizer = trainer.optimizers[0]
            logger.info(f"   Optimizer: {optimizer.__class__.__name__}")
            if hasattr(optimizer, 'param_groups'):
                lr = optimizer.param_groups[0]['lr']
                logger.info(f"   Learning Rate: {lr}")


class CheckpointMetricsCallback(Callback):
    """Custom callback to manage checkpoints and metrics files without subfolders."""

    def __init__(self, checkpoints_dir: Union[str, Path]):
        super().__init__()
        self.checkpoints_dir = Path(checkpoints_dir)
        self.best_mae = float('inf')
        self.best_epoch = -1
        self.current_checkpoint_path = None

    @rank_zero_only
    def on_train_epoch_end(self, trainer, pl_module):
        """Save latest checkpoint at the end of each epoch (no individual epoch checkpoints)."""
        current_epoch = trainer.current_epoch

        # Create latest directory if it doesn't exist
        latest_dir = self.checkpoints_dir / "latest"
        latest_dir.mkdir(parents=True, exist_ok=True)

        # Save current model as latest checkpoint
        latest_path = latest_dir / "latest.ckpt"
        trainer.save_checkpoint(latest_path)

        logger.info(f"Latest checkpoint updated: latest/latest.ckpt (Epoch {current_epoch})")

    @rank_zero_only
    def on_validation_end(self, trainer, pl_module):
        """Update best checkpoint and metrics file after ALL validation is complete."""
        current_epoch = trainer.current_epoch
        
        # CRITICAL FIX: Simplified sanity check detection to avoid false positives
        
        # Only check if this is a sanity check based on trainer state, not epoch number
        # Lightning's sanity check happens before real training starts
        is_sanity_check = trainer.sanity_checking if hasattr(trainer, 'sanity_checking') else False
        
        if is_sanity_check:
            logger.info(f"Skipping checkpoint update during Lightning sanity check")
            return
        
        # Additional check: if validation outputs exist and look like sanity check
        if hasattr(pl_module, 'validation_outputs') and pl_module.validation_outputs:
            total_samples = sum(len(output['predictions_denorm']) if output['predictions_denorm'].dim() > 0 
                               else 1 for output in pl_module.validation_outputs)
            if total_samples < 10:  # Very small validation set indicates sanity check
                logger.info(f"Skipping checkpoint update during sanity check ({total_samples} samples)")
                return
        
        # Get current validation MAE - this should now be available after Lightning module processing
        current_mae = safe_get_metric(trainer.callback_metrics, 'val/mae', 'checkpoint_callback', warn_missing=False)
        
        if current_mae == 0.0:
            # Try to wait briefly for the metric to be available and check multiple sources
            import time
            time.sleep(0.1)  # Brief wait
            
            # Try callback_metrics again
            current_mae = safe_get_metric(trainer.callback_metrics, 'val/mae', 'checkpoint_callback', warn_missing=False)
            
            # Try logged_metrics as backup
            if current_mae == 0.0 and hasattr(trainer, 'logged_metrics'):
                current_mae = safe_get_metric(trainer.logged_metrics, 'val/mae', 'logged_metrics', warn_missing=False)
                
            # Try progress_bar_metrics as another backup
            if current_mae == 0.0 and hasattr(trainer, 'progress_bar_metrics'):
                current_mae = safe_get_metric(trainer.progress_bar_metrics, 'val/mae', 'progress_bar_metrics', warn_missing=False)
                
        if current_mae == 0.0:
            logger.warning(f"val/mae metric still not available at epoch {current_epoch} - trying val/loss as fallback")
            # Fallback to validation loss if MAE not available
            current_mae = safe_get_metric(trainer.callback_metrics, 'val/loss', 'checkpoint_callback', warn_missing=True)
            if current_mae == 0.0:
                logger.error("No validation metrics available - skipping checkpoint update")
                return
            else:
                logger.info(f"Using val/loss={current_mae:.4f} as checkpoint metric")
        else:
            logger.info(f"Found val/mae={current_mae:.4f} for checkpoint evaluation")

        # Get all current metrics with safe access
        train_loss = safe_get_metric(trainer.callback_metrics, 'train/loss', 'checkpoint_callback', warn_missing=False)
        train_mae = safe_get_metric(trainer.callback_metrics, 'train/mae', 'checkpoint_callback', warn_missing=False) 
        val_loss = safe_get_metric(trainer.callback_metrics, 'val/loss', 'checkpoint_callback', warn_missing=False)
        val_rmse = safe_get_metric(trainer.callback_metrics, 'val/rmse', 'checkpoint_callback', warn_missing=False)

        # Log current metrics for transparency
        logger.info(f"Epoch {current_epoch}: Current MAE = {current_mae:.4f}, Best MAE = {self.best_mae:.4f}")

        # Check if this is the best MAE so far
        if current_mae < self.best_mae:
            previous_best = self.best_mae
            self.best_mae = current_mae
            self.best_epoch = current_epoch

            logger.info(f"New best checkpoint: MAE improved from {previous_best:.4f} to {current_mae:.4f}")

            # Create best directory if it doesn't exist
            best_dir = self.checkpoints_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)

            # Save current model as best checkpoint
            best_path = best_dir / "best.ckpt"
            trainer.save_checkpoint(best_path)

            # Create best epoch summary file (as requested in requirements)
            best_summary_file = self.checkpoints_dir / f"epoch{current_epoch:03d}_mae={current_mae:.3f}.txt"
            
            # Remove any previous best epoch summary files
            import glob
            old_summaries = glob.glob(str(self.checkpoints_dir / "epoch*_mae=*.txt"))
            for old_file in old_summaries:
                try:
                    os.remove(old_file)
                except OSError:
                    pass
            
            # Write best epoch summary
            with open(best_summary_file, 'w') as f:
                f.write(f"Best Epoch Summary\n")
                f.write(f"Epoch: {current_epoch}\n")
                f.write(f"Train Loss: {train_loss:.4f}\n")
                f.write(f"Train MAE: {train_mae:.4f}\n")
                f.write(f"Val Loss: {val_loss:.4f}\n")
                f.write(f"Val MAE: {current_mae:.4f}\n")
                f.write(f"Val RMSE: {val_rmse:.4f}\n")
                f.write(f"Best MAE: {self.best_mae:.4f}\n")
                f.write(f"Checkpoint: best/best.ckpt\n")

            logger.info(f"Best checkpoint saved (MAE: {current_mae:.4f})")
        else:
            logger.info(f"No improvement (MAE: {current_mae:.4f} >= {self.best_mae:.4f})")

    def _cleanup_old_metrics(self):
        """Remove old metrics files, keep only the current best."""
        # This method is no longer needed as we only keep the best epoch summary
        pass


class SampleVisualizationCallback(Callback):
    """Callback to visualize and log sample information at the start of training."""

    def __init__(self, output_dir: str = None):
        super().__init__()
        self.output_dir = Path(output_dir) if output_dir else None
        self.sample_logged = False

    @rank_zero_only
    def on_train_start(self, trainer, pl_module):
        """Log training start information."""
        logger.info("=" * 60)
        logger.info("TRAINING STARTED")
        logger.info("=" * 60)
        logger.info(f"   Model: {pl_module.__class__.__name__}")
        logger.info(f"   Parameters: {sum(p.numel() for p in pl_module.parameters()):,}")
        logger.info(f"   Max Epochs: {trainer.max_epochs}")
        logger.info(f"   Device: {trainer.strategy.root_device}")
        logger.info("=" * 60)

    @rank_zero_only
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Save sample visualization to visualizations folder at the start of first training batch."""
        # Only process for first batch of first epoch and only once
        if not self.sample_logged and trainer.current_epoch == 0 and batch_idx == 0:
            # Create visualizations directory if output_dir is provided
            if self.output_dir:
                # output_dir is now already the visualizations directory
                vis_file = self.output_dir / "sample_visualization.txt"
            else:
                vis_file = None

            # Handle single vs dual modality for visualization
            if "t1" in batch and "t2" in batch:
                # Dual modality
                t1_input = batch["t1"]
                t2_input = batch["t2"]
                is_single_modality = False
            elif "t1" in batch:
                # Single T1 modality
                t1_input = batch["t1"]
                t2_input = None
                is_single_modality = True
            elif "t2" in batch:
                # Single T2 modality
                t1_input = None
                t2_input = batch["t2"]
                is_single_modality = True
            else:
                raise ValueError(f"Unexpected batch keys: {list(batch.keys())}")

            targets = batch["label"]

            # Create matplotlib visualization
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec

            # Prepare visualization content
            vis_content = "=" * 60 + "\n"
            vis_content += "SAMPLE VISUALIZATION (First Training Batch)\n"
            vis_content += "=" * 60 + "\n\n"

            # T1 information
            if t1_input is not None:
                vis_content += "T1 MODALITY:\n"
                vis_content += f"   Shape: {t1_input.shape}\n"
                vis_content += f"   Dtype: {t1_input.dtype}\n"
                vis_content += f"   Value Range: [{t1_input.min().item():.4f}, {t1_input.max().item():.4f}]\n"
                vis_content += f"   Mean: {t1_input.mean().item():.4f}, Std: {t1_input.std().item():.4f}\n\n"
            else:
                vis_content += "T1 MODALITY: Not available (Single T2 modality mode)\n\n"

            # T2 information
            if t2_input is not None:
                vis_content += "T2 MODALITY:\n"
                vis_content += f"   Shape: {t2_input.shape}\n"
                vis_content += f"   Dtype: {t2_input.dtype}\n"
                vis_content += f"   Value Range: [{t2_input.min().item():.4f}, {t2_input.max().item():.4f}]\n"
                vis_content += f"   Mean: {t2_input.mean().item():.4f}, Std: {t2_input.std().item():.4f}\n\n"
            else:
                vis_content += "T2 MODALITY: Not available (Single T1 modality mode)\n\n"

            # Label information
            vis_content += "LABELS:\n"
            vis_content += f"   Shape: {targets.shape}\n"
            vis_content += f"   Dtype: {targets.dtype}\n"
            vis_content += f"   Value Range: [{targets.min().item():.4f}, {targets.max().item():.4f}]\n"
            vis_content += f"   Mean: {targets.mean().item():.4f}, Std: {targets.std().item():.4f}\n\n"

            # Batch information
            vis_content += "📦 BATCH INFO:\n"
            batch_size = t1_input.shape[0] if t1_input is not None else t2_input.shape[0]
            vis_content += f"   Batch Size: {batch_size}\n"
            subject_ids = batch.get('subject_id', ['N/A'])
            if isinstance(subject_ids, list):
                vis_content += f"   Subject IDs: {subject_ids}\n"
            else:
                vis_content += f"   Subject ID: {subject_ids}\n"
            vis_content += f"   Format: {batch.get('format', 'N/A')}\n\n"

            # Data preprocessing info
            vis_content += "PREPROCESSING INFO:\n"
            vis_content += f"   Normalization: Volume-wise Z-score (Yucca pipeline)\n"
            vis_content += f"   Cropping: To nonzero regions\n"
            vis_content += f"   Target Spacing: {getattr(pl_module.model, 'target_spacing', 'Auto')}\n"
            vis_content += f"   Patch Size: {getattr(pl_module.model, 'patch_size', 'Auto')}\n\n"

            vis_content += "YUCCA PIPELINE ANALYSIS:\n"
            vis_content += f"   Stage 1: Crop to nonzero regions + Volume-wise Z-score normalization\n"
            vis_content += f"   Stage 2: Resize/crop to target patch size [{pl_module.model.patch_size[0]}, {pl_module.model.patch_size[1]}, {pl_module.model.patch_size[2]}]\n"
            vis_content += f"   Normalization: volume_wise_znorm (Z-score per volume)\n"
            vis_content += f"   Original .npy range: [0.0000, 1.0000] (already normalized)\n"
            vis_content += f"   After Stage 1: [-3.0, +3.0] (Z-score normalized, ~99.7% within range)\n"
            vis_content += f"   After Stage 2: [-3.0, +3.0] (same range, resized to target size)\n\n"

            vis_content += "=" * 60 + "\n"

            # Create matplotlib figure
            if is_single_modality:
                # Single modality visualization
                fig = plt.figure(figsize=(16, 10))
                gs = gridspec.GridSpec(2, 4, figure=fig)

                # Determine which modality to visualize
                if t1_input is not None:
                    modality_input = t1_input
                    modality_name = "T1"
                    hist_color = 'blue'
                    slice_cmap = 'Blues'
                else:
                    modality_input = t2_input
                    modality_name = "T2"
                    hist_color = 'red'
                    slice_cmap = 'Reds'

                # Plot main slice
                ax1 = fig.add_subplot(gs[0, 0])
                main_slice = modality_input[0, 0, :, :, modality_input.shape[-1]//2].cpu().numpy()
                # Normalize intensity to [0,1] for visualization
                main_slice_norm = (main_slice - main_slice.min()) / (main_slice.max() - main_slice.min() + 1e-8)
                im1 = ax1.imshow(main_slice_norm, cmap=slice_cmap, vmin=0, vmax=1)
                ax1.set_title(f'{modality_name} - Slice {modality_input.shape[-1]//2}')
                ax1.axis('off')
                plt.colorbar(im1, ax=ax1, shrink=0.8)

                # Plot histogram
                ax2 = fig.add_subplot(gs[0, 1])
                modality_cpu = modality_input[0, 0].cpu().numpy().flatten()
                ax2.hist(modality_cpu, bins=50, alpha=0.7, color=hist_color, density=True)
                ax2.set_title(f'{modality_name} Intensity Distribution')
                ax2.set_xlabel('Intensity')
                ax2.set_ylabel('Density')
                ax2.grid(True, alpha=0.3)

                # Plot age distribution
                ax3 = fig.add_subplot(gs[0, 2])
                targets_cpu = targets.cpu().numpy()
                ax3.hist(targets_cpu, bins=20, alpha=0.7, color='green', density=True)
                ax3.set_title('Age Distribution (Normalized)')
                ax3.set_xlabel('Normalized Age')
                ax3.set_ylabel('Density')
                ax3.grid(True, alpha=0.3)

                # Plot sample predictions vs targets (dummy plot for now)
                ax4 = fig.add_subplot(gs[0, 3])
                targets_sample = targets_cpu[:10]
                ax4.scatter(targets_sample, targets_sample, alpha=0.6, color='purple')
                ax4.plot([targets_cpu.min(), targets_cpu.max()], [targets_cpu.min(), targets_cpu.max()], 'r--', alpha=0.8)
                ax4.set_title('Sample Targets vs Targets\n(Perfect correlation line)')
                ax4.set_xlabel('Target Age')
                ax4.set_ylabel('Target Age')
                ax4.grid(True, alpha=0.3)

                # Plot multiple slices (fit within grid constraints)
                middle_slice = modality_input.shape[-1] // 2
                num_slices = min(4, modality_input.shape[-1])  # Limit to 4 slices to fit grid
                for i in range(num_slices):
                    slice_idx = max(0, min(modality_input.shape[-1]-1, middle_slice - 2 + i))
                    ax = fig.add_subplot(gs[1, i])
                    slice_data = modality_input[0, 0, :, :, slice_idx].cpu().numpy()
                    # Normalize intensity to [0,1] for visualization
                    slice_data_norm = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min() + 1e-8)
                    ax.imshow(slice_data_norm, cmap=slice_cmap, vmin=0, vmax=1)
                    ax.set_title(f'{modality_name} Slice {slice_idx}')
                    ax.axis('off')

                plt.tight_layout()

            else:
                fig = plt.figure(figsize=(16, 10))
                gs = gridspec.GridSpec(3, 4, figure=fig)

                # Plot T1 slices
                ax1 = fig.add_subplot(gs[0, 0])
                t1_slice = t1_input[0, 0, :, :, t1_input.shape[-1]//2].cpu().numpy()
                # Normalize intensity to [0,1] for visualization
                t1_slice_norm = (t1_slice - t1_slice.min()) / (t1_slice.max() - t1_slice.min() + 1e-8)
                im1 = ax1.imshow(t1_slice_norm, cmap='gray', vmin=0, vmax=1)
                ax1.set_title(f'T1 - Slice {t1_input.shape[-1]//2}')
                ax1.axis('off')
                plt.colorbar(im1, ax=ax1, shrink=0.8)

                # Plot T2 slices
                ax2 = fig.add_subplot(gs[0, 1])
                t2_slice = t2_input[0, 0, :, :, t2_input.shape[-1]//2].cpu().numpy()
                # Normalize intensity to [0,1] for visualization
                t2_slice_norm = (t2_slice - t2_slice.min()) / (t2_slice.max() - t2_slice.min() + 1e-8)
                im2 = ax2.imshow(t2_slice_norm, cmap='gray', vmin=0, vmax=1)
                ax2.set_title(f'T2 - Slice {t2_input.shape[-1]//2}')
                ax2.axis('off')
                plt.colorbar(im2, ax=ax2, shrink=0.8)

                # Plot T1 histogram
                ax3 = fig.add_subplot(gs[0, 2])
                t1_cpu = t1_input[0, 0].cpu().numpy().flatten()
                ax3.hist(t1_cpu, bins=50, alpha=0.7, color='blue', density=True)
                ax3.set_title('T1 Intensity Distribution')
                ax3.set_xlabel('Intensity')
                ax3.set_ylabel('Density')
                ax3.grid(True, alpha=0.3)

                # Plot T2 histogram
                ax4 = fig.add_subplot(gs[0, 3])
                t2_cpu = t2_input[0, 0].cpu().numpy().flatten()
                ax4.hist(t2_cpu, bins=50, alpha=0.7, color='red', density=True)
                ax4.set_title('T2 Intensity Distribution')
                ax4.set_xlabel('Intensity')
                ax4.set_ylabel('Density')
                ax4.grid(True, alpha=0.3)

                # Plot middle slices for all modalities
                middle_slice = t1_input.shape[-1] // 2
                for i in range(min(4, t1_input.shape[-1])):  # Show up to 4 slices
                    slice_idx = max(0, min(t1_input.shape[-1]-1, middle_slice - 2 + i))

                    # T1 slice
                    ax = fig.add_subplot(gs[1, i])
                    t1_data = t1_input[0, 0, :, :, slice_idx].cpu().numpy()
                    # Normalize intensity to [0,1] for visualization
                    t1_data_norm = (t1_data - t1_data.min()) / (t1_data.max() - t1_data.min() + 1e-8)
                    ax.imshow(t1_data_norm, cmap='gray', vmin=0, vmax=1)
                    ax.set_title(f'T1 Slice {slice_idx}')
                    ax.axis('off')

                # Plot different slices for T2
                for i in range(min(4, t2_input.shape[-1])):
                    slice_idx = max(0, min(t2_input.shape[-1]-1, middle_slice - 2 + i))

                    # T2 slice
                    ax = fig.add_subplot(gs[2, i])
                    t2_data = t2_input[0, 0, :, :, slice_idx].cpu().numpy()
                    # Normalize intensity to [0,1] for visualization
                    t2_data_norm = (t2_data - t2_data.min()) / (t2_data.max() - t2_data.min() + 1e-8)
                    ax.imshow(t2_data_norm, cmap='gray', vmin=0, vmax=1)
                    ax.set_title(f'T2 Slice {slice_idx}')
                    ax.axis('off')

                plt.tight_layout()

            # Save visualization if vis directory exists
            if vis_file:
                # Save text content
                with open(vis_file, 'w') as f:
                    f.write(vis_content)

                # Save matplotlib figure (only if it exists)
                if fig is not None:
                    vis_image_file = vis_file.parent / "sample_visualization.png"
                    fig.savefig(vis_image_file, dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    logger.info(f"Sample plots saved to: {vis_image_file}")
                else:
                    logger.info("Matplotlib visualization skipped for single modality")

                logger.info(f"Sample visualization saved to: {vis_file}")
            elif fig is not None:
                plt.close(fig)

            # Log to console
            logger.info("SAMPLE VISUALIZATION (First Training Batch)")
            logger.info("-" * 50)
            if t1_input is not None and t2_input is not None:
                logger.info(f"T1 Shape: {t1_input.shape}, T2 Shape: {t2_input.shape}")
            elif t1_input is not None:
                logger.info(f"T1 Shape: {t1_input.shape}")
            elif t2_input is not None:
                logger.info(f"T2 Shape: {t2_input.shape}")
            else:
                logger.info("No modality data available for visualization")
            batch_size = t1_input.shape[0] if t1_input is not None else t2_input.shape[0]
            logger.info(f"Labels Shape: {targets.shape}, Batch Size: {batch_size}")
            logger.info(f"Subject IDs: {batch.get('subject_id', 'N/A')}")

            self.sample_logged = True


class AgeNormalizationCallback(Callback):
    """Callback to monitor age normalization effectiveness."""

    @rank_zero_only
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """Monitor age normalization on validation batches."""
        if batch_idx == 0:  # Only check first batch per epoch
            t1_input = batch["t1"]
            t2_input = batch["t2"]
            targets = batch["label"].squeeze()

            # Get predictions
            with torch.no_grad():
                predictions = pl_module.forward(t1_input, t2_input).squeeze()

            # Check if targets are normalized (should be ~0 mean, ~1 std if properly normalized)
            target_mean = targets.mean().item()
            target_std = targets.std().item()
            pred_mean = predictions.mean().item()
            pred_std = predictions.std().item()

            logger.info(
                f"Age Normalization Check (Batch {batch_idx}):\n"
                f"   Targets - Mean: {target_mean:.4f}, Std: {target_std:.4f}\n"
                f"   Predictions - Mean: {pred_mean:.4f}, Std: {pred_std:.4f}"
            )

            # Check if targets are reasonable for z-score normalization
            # Note: For age normalization (age-61.87)/15.09, we expect mean≈0 but can vary with dataset
            # Standard deviation should be reasonable (not too small/large)
            if abs(target_mean) > 3.0 or target_std < 0.01 or target_std > 3.0:
                logger.warning(f"Target normalization looks unusual! Mean: {target_mean:.4f}, Std: {target_std:.4f}")
                logger.warning("This may indicate normalization issues in preprocessing.")
            else:
                logger.debug(f"Age normalization looks reasonable (z-score normalized ages)")


class TrainingMetricsPlotCallback(Callback):
    """Callback for generating training metrics plots with single filename overwriting."""
    
    def __init__(self, plot_dir: str, plot_filename: str = "training_metrics.png", plot_every_n_epochs: int = 1, smooth_window: int = 10):
        super().__init__()
        self.plot_dir = Path(plot_dir)
        self.plot_filename = plot_filename
        self.plot_every_n_epochs = plot_every_n_epochs
        self.smooth_window = smooth_window
        self.plot_dir.mkdir(parents=True, exist_ok=True)

        # Metrics storage - now epoch-based
        self.epoch_metrics = {
            'epochs': [],
            'train_losses': [],
            'val_losses': [],
            'train_maes': [],
            'val_maes': [],
            'encoder_lrs': [],
            'head_lrs': []
        }

        # Import matplotlib - fail fast if not available
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt = plt

    @rank_zero_only
    def on_train_epoch_end(self, trainer, pl_module):
        """Collect training metrics at the end of each epoch."""
        current_epoch = trainer.current_epoch

        # Collect metrics from callback_metrics - use safe getter
        train_loss = safe_get_metric(trainer.callback_metrics, 'train/loss', 'callback_metrics')
        train_mae = safe_get_metric(trainer.callback_metrics, 'train/mae', 'callback_metrics')

        # Convert tensors to scalars if needed
        if hasattr(train_loss, 'item'):
            train_loss = train_loss.item()
        if hasattr(train_mae, 'item'):
            train_mae = train_mae.item()

        # Get learning rates from optimizer
        encoder_lr = 0
        head_lr = 0
        if trainer.optimizers:
            optimizer = trainer.optimizers[0]
            if hasattr(optimizer, 'param_groups'):
                for group in optimizer.param_groups:
                    if group.get('name') == 'encoder':
                        encoder_lr = group['lr']
                    elif group.get('name') == 'head':
                        head_lr = group['lr']
                    else:
                        # If no names, use first group as head LR
                        head_lr = group['lr']

        # Store training metrics
        self.epoch_metrics['epochs'].append(current_epoch)
        self.epoch_metrics['train_losses'].append(train_loss)
        self.epoch_metrics['train_maes'].append(train_mae)
        self.epoch_metrics['encoder_lrs'].append(encoder_lr)
        self.epoch_metrics['head_lrs'].append(head_lr)

        # Update plot after training epoch ends (when both train and val metrics are available)
        self._update_plot()

    @rank_zero_only
    def on_validation_epoch_end(self, trainer, pl_module):
        """Collect validation metrics at the end of each epoch."""
        current_epoch = trainer.current_epoch

        # Collect validation metrics - use safe getter
        val_loss = safe_get_metric(trainer.callback_metrics, 'val/loss', 'callback_metrics')
        val_mae = safe_get_metric(trainer.callback_metrics, 'val/mae', 'callback_metrics')

        # Convert tensors to scalars if needed
        if hasattr(val_loss, 'item'):
            val_loss = val_loss.item()
        if hasattr(val_mae, 'item'):
            val_mae = val_mae.item()

        # Store validation metrics properly
        # Ensure arrays are long enough
        while len(self.epoch_metrics['val_losses']) <= current_epoch:
            self.epoch_metrics['val_losses'].append(None)
        while len(self.epoch_metrics['val_maes']) <= current_epoch:
            self.epoch_metrics['val_maes'].append(None)
            
        # Set the actual validation metrics for this epoch
        self.epoch_metrics['val_losses'][current_epoch] = val_loss
        self.epoch_metrics['val_maes'][current_epoch] = val_mae

        # Don't update plot here - wait for training epoch to end

    def _smooth_data(self, data: List[float], window_size: int) -> List[float]:
        """Apply moving average smoothing to data."""
        if len(data) < window_size or window_size <= 1:
            return data

        smoothed = []
        for i in range(len(data)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(data), i + window_size // 2 + 1)
            smoothed.append(sum(data[start_idx:end_idx]) / len(data[start_idx:end_idx]))
        return smoothed

    def _update_plot(self):
        """Generate and save the three required plots."""
        if not self.epoch_metrics['epochs']:
            return

        # Ensure all metrics align with epochs, handling None values properly
        def prepare_plot_data(metric_list, epochs):
            """Prepare metric data for plotting, filtering out None values."""
            if not metric_list:
                return [], []
                
            # Create pairs of (epoch, metric) and filter out None values
            valid_pairs = []
            for i, (epoch, metric) in enumerate(zip(epochs, metric_list)):
                if metric is not None and not (isinstance(metric, float) and metric == 0.0 and i > 0):
                    # Skip zero values that are likely artifacts (except epoch 0)
                    valid_pairs.append((epoch, metric))
            
            if not valid_pairs:
                return [], []
                
            # Separate back into epochs and values
            valid_epochs, valid_metrics = zip(*valid_pairs)
            return list(valid_epochs), list(valid_metrics)

        # Prepare data for plotting
        epochs = self.epoch_metrics['epochs']
        
        # Training metrics (should always be available)
        train_epochs, train_losses = prepare_plot_data(self.epoch_metrics['train_losses'], epochs)
        _, train_maes = prepare_plot_data(self.epoch_metrics['train_maes'], epochs)
        
        # Validation metrics (might have None values)
        val_epochs, val_losses = prepare_plot_data(self.epoch_metrics['val_losses'], epochs)
        _, val_maes = prepare_plot_data(self.epoch_metrics['val_maes'], epochs)
        
        # Learning rate data
        lr_epochs, encoder_lrs = prepare_plot_data(self.epoch_metrics['encoder_lrs'], epochs)
        _, head_lrs = prepare_plot_data(self.epoch_metrics['head_lrs'], epochs)

        # Create figure with 3 subplots
        fig, (ax1, ax2, ax3) = self.plt.subplots(3, 1, figsize=(12, 15))

        # Plot 1: Loss comparison with smoothing for train loss
        if train_losses:
            train_losses_smoothed = self._smooth_data(train_losses, self.smooth_window)
            # Plot original train loss (light color)
            ax1.plot(train_epochs, train_losses, 'lightblue', alpha=0.5, linewidth=1, label='Train Loss (raw)')
            # Plot smoothed train loss (deep color)
            ax1.plot(train_epochs, train_losses_smoothed, 'darkblue', linewidth=2, label='Train Loss (smoothed)')
        
        # Plot validation loss (original, no smoothing)
        if val_losses:
            ax1.plot(val_epochs, val_losses, 'r-', linewidth=2, label='Val Loss')
            
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training vs Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: MAE comparison
        if train_maes:
            ax2.plot(train_epochs, train_maes, 'b-', label='Train MAE', linewidth=2)
        if val_maes:
            ax2.plot(val_epochs, val_maes, 'r-', label='Val MAE', linewidth=2)
            
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.set_title('Training vs Validation MAE')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: Learning rate curves
        if encoder_lrs:
            ax3.plot(lr_epochs, encoder_lrs, 'g-', label='Encoder LR', linewidth=2)
        if head_lrs:
            ax3.plot(lr_epochs, head_lrs, 'm-', label='Head LR', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_title('Learning Rate Schedule')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_yscale('log')

        # Adjust layout and save (overwrite existing file)
        self.plt.tight_layout()
        plot_path = self.plot_dir / self.plot_filename
        self.plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        self.plt.close(fig)

        logger.info(f"Training metrics plot updated: {plot_path}")


class Task3LightningModule(L.LightningModule):
    """
    PyTorch Lightning module for Task 3 training.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, use_pretrained: bool = True):
        super().__init__()

        # Load configuration
        if config is None:
            config = get_task3_config()
        self.config = config

        # Load training hyperparameters
        self.training_config = get_training_hyperparams()

        # Initialize model with optional pretrained weights
        self.use_pretrained = use_pretrained
        if use_pretrained:
            # Try to load T1 and T2 pretrained weights
            pretrained_paths = self._get_pretrained_paths()
            if pretrained_paths:
                logger.info("Loading pretrained weights for T1/T2 modalities...")
                # Create model first
                self.model = create_task3_fusion_model(config)
                # Then load our custom weights with key matching counter
                self._load_modality_weights(pretrained_paths)
            else:
                logger.info("No pretrained weights found, using random initialization")
                self.model = create_task3_fusion_model(config)
        else:
            logger.info("Skipping pretrained weights, using random initialization")
            self.model = create_task3_fusion_model(config)

        # Initialize loss functions
        self.mae_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()

        # Age normalization parameters
        self.age_mean = config["age_mean"]
        self.age_std = config["age_std"]

        # Storage for validation outputs (Lightning v2.0+ pattern)
        self.validation_outputs = []

        # Save hyperparameters
        self.save_hyperparameters(ignore=['config', 'model', 'training_config'])

    def _get_pretrained_paths(self) -> Dict[str, str]:
        """Get paths to pretrained T1 and T2 checkpoints."""
        pretrained_paths = {}

        # Use paths from config if available
        if hasattr(self, 'config') and 'pretrained_ckpt_paths' in self.config:
            ckpt_paths = self.config['pretrained_ckpt_paths']
            for modality, path in ckpt_paths.items():
                if path and os.path.exists(path):
                    pretrained_paths[modality] = path
        else:
            # Fallback to environment variable or default relative path
            ckpt_dir = Path(os.environ.get("CKPT_DIR", "../../ckpt"))

            # Look for T1 and T2 checkpoints
            t1_ckpt = ckpt_dir / "t1.ckpt"
            t2_ckpt = ckpt_dir / "t2.ckpt"

            if t1_ckpt.exists():
                pretrained_paths['t1'] = str(t1_ckpt)
            if t2_ckpt.exists():
                pretrained_paths['t2'] = str(t2_ckpt)

        return pretrained_paths

    def _load_modality_weights(self, pretrained_paths: Dict[str, str]):
        """Load pretrained weights for specific modalities."""
        loaded_modalities = []
        failed_modalities = []

        # Determine which modalities to load based on model configuration
        modalities_to_load = []
        if self.model.use_single_modality:
            # Single modality mode - only load the specified modality
            modalities_to_load = [self.model.single_modality.lower()]
            logger.info(f"   📍 Single modality mode: {self.model.single_modality}")
        else:
            # Dual modality mode - load both modalities
            modalities_to_load = ["t1", "t2"]
            logger.info("   📍 Dual modality mode: T1 + T2")

        for modality in modalities_to_load:
            if modality not in pretrained_paths:
                logger.warning(f"   No checkpoint path provided for {modality.upper()}")
                failed_modalities.append(modality)
                continue

            ckpt_path = pretrained_paths[modality]
            if not ckpt_path or not os.path.exists(ckpt_path):
                logger.warning(f"   {modality.upper()} checkpoint not found: {ckpt_path}")
                failed_modalities.append(modality)
                continue

            logger.info(f"   Loading {modality.upper()} weights from: {ckpt_path}")

            try:
                # Load full checkpoint (not just weights_only)
                checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)

                if "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                else:
                    state_dict = checkpoint

                # Count actual tensor parameters
                tensor_params = [k for k, v in state_dict.items() if isinstance(v, torch.Tensor)]
                total_params = sum(v.numel() for v in state_dict.values() if isinstance(v, torch.Tensor))

                logger.info(f"   {modality.upper()} weights: {len(tensor_params)} tensors, {total_params:,} parameters")

                # Load weights into the appropriate encoder
                if self.model.use_single_modality:
                    # Single modality - load into the corresponding encoder
                    if modality == "t2" and self.model.t2_encoder is not None:
                        self._load_encoder_weights(self.model.t2_encoder, state_dict, "T2")
                        loaded_modalities.append("t2")
                    elif modality == "t1" and self.model.t1_encoder is not None:
                        self._load_encoder_weights(self.model.t1_encoder, state_dict, "T1")
                        loaded_modalities.append("t1")
                    else:
                        logger.warning(f"   No {modality.upper()} encoder available in single modality mode")
                        failed_modalities.append(modality)
                else:
                    # Dual modality - load into corresponding encoders
                    if modality == "t2" and self.model.t2_encoder is not None:
                        self._load_encoder_weights(self.model.t2_encoder, state_dict, "T2")
                        loaded_modalities.append("t2")
                    elif modality == "t1" and self.model.t1_encoder is not None:
                        self._load_encoder_weights(self.model.t1_encoder, state_dict, "T1")
                        loaded_modalities.append("t1")
                    else:
                        logger.warning(f"   No {modality.upper()} encoder available in dual modality mode")
                        failed_modalities.append(modality)

            except Exception as e:
                logger.error(f"   Failed to load {modality.upper()} weights: {e}")
                failed_modalities.append(modality)

        if loaded_modalities:
            logger.info(f"Successfully loaded weights for: {', '.join([m.upper() for m in loaded_modalities])}")

        if failed_modalities:
            logger.warning(f"Failed to load weights for: {', '.join([m.upper() for m in failed_modalities])}")

        logger.info("Task3LightningModule initialized")
        logger.info(f"   Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def _load_encoder_weights(self, encoder, state_dict, modality_name):
        """Load weights into a specific encoder with comprehensive Yucca checkpoint mapping."""
        try:
            # Get original encoder parameters for comparison
            original_encoder_keys = set(encoder.state_dict().keys())

            # Filter checkpoint to only include encoder parameters and add encoder prefix
            encoder_state_dict = {}
            checkpoint_encoder_keys = []

            for key, value in state_dict.items():
                if key.startswith('model.encoder.'):
                    # Remove the 'model.encoder.' prefix and add 'encoder.' prefix to match our UNetXLEncoder structure
                    local_key = key.replace('model.encoder.', 'encoder.', 1)
                    encoder_state_dict[local_key] = value
                    checkpoint_encoder_keys.append(local_key)

            checkpoint_encoder_keys = set(checkpoint_encoder_keys)

            # Load the filtered weights with strict=False to handle BatchNorm differences
            missing_keys, unexpected_keys = encoder.load_state_dict(encoder_state_dict, strict=False)



            # Filter out BatchNorm running stats from missing keys (these are expected to be missing)
            batch_norm_stats = {'running_mean', 'running_var', 'num_batches_tracked'}
            filtered_missing_keys = []
            for key in missing_keys:
                # Only consider it missing if it's not a BatchNorm running stat
                parts = key.split('.')
                if len(parts) >= 3 and parts[-1] in batch_norm_stats:
                    # This is a BatchNorm running stat, expected to be missing
                    continue
                filtered_missing_keys.append(key)

            # Calculate matching statistics correctly
            # missing_keys are keys in our model but NOT in checkpoint
            # unexpected_keys are keys in checkpoint but NOT in our model (should be 0)
            total_original = len(original_encoder_keys)
            total_checkpoint = len(checkpoint_encoder_keys)
            total_missing = len(filtered_missing_keys)  # Keys missing from checkpoint (excluding BN stats)
            total_unexpected = len(unexpected_keys)  # Keys in checkpoint but not in our model
            total_matched = total_checkpoint - total_unexpected  # Successfully loaded keys

            # Log detailed statistics
            logger.info(f"   {modality_name} encoder key matching statistics:")
            logger.info(f"      Original encoder keys: {total_original}")
            logger.info(f"      Checkpoint encoder keys: {total_checkpoint}")
            logger.info(f"      Matched keys: {total_matched}")
            logger.info(f"      Missing keys (excluding BN stats): {total_missing}")
            logger.info(f"      Unexpected keys: {total_unexpected}")
            logger.info(f"      BatchNorm stats: {len(missing_keys) - len(filtered_missing_keys)} (expected missing)")

            # Show match percentage
            if total_checkpoint > 0:
                match_percentage = (total_matched / total_checkpoint) * 100
                logger.info(f"      Match rate: {match_percentage:.1f}%")

            # Show key mapping examples
            if checkpoint_encoder_keys and len(list(checkpoint_encoder_keys)) <= 5:
                logger.info("      Key mappings (first 5):")
                for i, key in enumerate(sorted(checkpoint_encoder_keys)):
                    if i >= 5:
                        break
                    logger.info(f"         model.encoder.{key} → {key}")

            # Show unexpected missing keys (not BatchNorm stats)
            if filtered_missing_keys and len(filtered_missing_keys) <= 3:
                logger.warning("      Missing keys (critical):")
                for key in filtered_missing_keys[:3]:
                    logger.warning(f"         {key}")
                if len(filtered_missing_keys) > 3:
                    logger.warning(f"         ... and {len(filtered_missing_keys) - 3} more")

            if total_missing == 0:
                logger.info(f"   {modality_name} encoder weights loaded perfectly!")
            else:
                logger.info(f"   {modality_name} encoder weights loaded with {total_missing} missing keys")

        except Exception as e:
            logger.error(f"   Failed to load {modality_name} encoder weights: {e}")
            raise

    def forward(self, t1: torch.Tensor = None, t2: torch.Tensor = None) -> torch.Tensor:
        """Forward pass through the model."""
        return self.model(t1, t2)

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        # Handle single vs dual modality
        if self.model.use_single_modality:
            if self.model.single_modality == "T2":
                modality_input = batch["t2"]
                predictions = self.forward(t2=modality_input).squeeze()
            elif self.model.single_modality == "T1":
                modality_input = batch["t1"]
                predictions = self.forward(t1=modality_input).squeeze()
        else:
            t1_input = batch["t1"]
            t2_input = batch["t2"]
            predictions = self.forward(t1_input, t2_input).squeeze()

        targets = batch["label"].squeeze()

        # Compute loss on normalized values (no denormalization for loss)
        loss = self.mae_loss(predictions, targets)

        # For logging, compute metrics on denormalized values
        predictions_denorm = predictions * self.age_std + self.age_mean
        targets_denorm = targets * self.age_std + self.age_mean
        mae = F.l1_loss(predictions_denorm, targets_denorm).item()
        mse = F.mse_loss(predictions_denorm, targets_denorm).item()

        # Log metrics: loss (normalized), mae/rmse (denormalized for interpretability)
        self.log('train/loss', loss.item(), prog_bar=True)
        self.log('train/mae', mae, prog_bar=True)
        self.log('train/rmse', np.sqrt(mse), prog_bar=True)

        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, float]:
        """Validation step - only compute loss per batch, accumulate for true metrics at epoch end."""

        # Handle single vs dual modality
        if self.model.use_single_modality:
            if self.model.single_modality == "T2":
                modality_input = batch["t2"]
                predictions = self.forward(t2=modality_input).squeeze()
            elif self.model.single_modality == "T1":
                modality_input = batch["t1"]
                predictions = self.forward(t1=modality_input).squeeze()
            else:
                raise ValueError(f"Unknown single modality: {self.model.single_modality}")
        else:
            t1_input = batch["t1"]
            t2_input = batch["t2"]
            predictions = self.forward(t1_input, t2_input).squeeze()

        targets = batch["label"].squeeze()

        # Compute loss on normalized values (same as training step)
        loss = self.mae_loss(predictions, targets)

        # Only log loss per batch - DO NOT log MAE/RMSE here as they will be incorrectly averaged
        self.log('val/loss', loss.item(), prog_bar=True, on_step=False, on_epoch=True)

        # Denormalize predictions and targets for true metrics computation
        predictions_denorm = predictions * self.age_std + self.age_mean
        targets_denorm = targets * self.age_std + self.age_mean

        # Store predictions and targets for TRUE metric computation at epoch end
        output = {
            'loss': loss.item(),
            'predictions_denorm': predictions_denorm.detach().cpu(),
            'targets_denorm': targets_denorm.detach().cpu(),
            'predictions_norm': predictions.detach().cpu(),
            'targets_norm': targets.detach().cpu()
        }
        
        # Store in instance attribute for epoch-end computation
        self.validation_outputs.append(output)
        
        return output

    def on_validation_epoch_end(self) -> None:
        """
        Compute TRUE validation metrics by accumulating all predictions and targets.
        This fixes the issue where Lightning averages per-batch MAE values.
        Uses Lightning v2.0+ pattern with instance attribute storage.
        """
        if not self.validation_outputs:
            logger.warning("No validation outputs found - this may indicate a validation issue")
            return
        
        # Check if this is Lightning's sanity check (typically 1-2 batches with few samples)
        total_samples = sum(len(output['predictions_denorm']) if output['predictions_denorm'].dim() > 0 
                           else 1 for output in self.validation_outputs)
        is_sanity_check = total_samples < 10  # Heuristic: < 10 samples likely sanity check
        
        if is_sanity_check:
            logger.info(f"Sanity check validation detected ({total_samples} samples) - computing metrics but not for checkpointing")
            
            # Compute sanity check metrics for logging only (not for Lightning/callbacks)
            first_output = self.validation_outputs[0]
            pred_denorm = first_output['predictions_denorm']
            targ_denorm = first_output['targets_denorm']
            
            if pred_denorm.dim() == 0:
                pred_denorm = pred_denorm.unsqueeze(0)
                targ_denorm = targ_denorm.unsqueeze(0)
            
            sanity_mae = F.l1_loss(pred_denorm, targ_denorm)
            
            # Log only for user information, DO NOT set callback_metrics during sanity check
            logger.info(f"Sanity check MAE: {sanity_mae:.4f} years (not indicative of model performance)")
            
            # Clear validation outputs to avoid confusion
            self.validation_outputs.clear()
            return
            
        # Normal validation processing for full validation runs
        logger.info(f"Full validation processing ({total_samples} samples)")
        
        # Accumulate all predictions and targets
        all_predictions_denorm = []
        all_targets_denorm = []
        
        for output in self.validation_outputs:
            pred_denorm = output['predictions_denorm']
            targ_denorm = output['targets_denorm']
            
            # Handle both single samples and batches
            if pred_denorm.dim() == 0:  # Single sample
                all_predictions_denorm.append(pred_denorm)
                all_targets_denorm.append(targ_denorm)
            else:  # Batch
                all_predictions_denorm.extend(pred_denorm)
                all_targets_denorm.extend(targ_denorm)
        
        # Convert to tensors
        all_predictions_denorm = torch.stack(all_predictions_denorm)
        all_targets_denorm = torch.stack(all_targets_denorm)
        
        # Compute TRUE metrics on denormalized values (actual ages)
        true_mae = F.l1_loss(all_predictions_denorm, all_targets_denorm)
        true_mse = F.mse_loss(all_predictions_denorm, all_targets_denorm)
        true_rmse = torch.sqrt(true_mse)
        
        # Compute correlation
        pred_np = all_predictions_denorm.float().numpy()
        targ_np = all_targets_denorm.float().numpy()
        correlation = np.corrcoef(pred_np, targ_np)[0, 1] if len(pred_np) > 1 else 0.0
        
        # Compute R²
        ss_res = torch.sum((all_targets_denorm - all_predictions_denorm) ** 2)
        ss_tot = torch.sum((all_targets_denorm - torch.mean(all_targets_denorm)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        # Log TRUE metrics - these are the authoritative values for callbacks
        # Note: These are computed on denormalized ages (actual years) for interpretability
        logger.info(f"Logging val/mae={true_mae:.4f} years (denormalized) to Lightning...")
        
        # CRITICAL: Use sync_dist=False to avoid distributed issues and immediate availability
        # Also use logger=False to prevent double logging but ensure callback availability
        self.log('val/mae', true_mae, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False, logger=True)
        self.log('val/rmse', true_rmse, prog_bar=True, on_step=False, on_epoch=True, sync_dist=False, logger=True)
        self.log('val/mse', true_mse, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False, logger=True)
        self.log('val/correlation', correlation, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False, logger=True)
        self.log('val/r2', r2, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False, logger=True)
        self.log('val/num_samples', len(all_predictions_denorm), prog_bar=False, on_step=False, on_epoch=True, sync_dist=False, logger=True)
        
        # Also compute normalized metrics for comparison with training loss
        all_predictions_norm = torch.stack([output['predictions_norm'] for output in self.validation_outputs for pred in output['predictions_norm']])
        all_targets_norm = torch.stack([output['targets_norm'] for output in self.validation_outputs for targ in output['targets_norm']])
        normalized_mae = F.l1_loss(all_predictions_norm, all_targets_norm)
        
        # Log normalized metrics (same scale as training loss) for debugging
        self.log('val/mae_normalized', normalized_mae, prog_bar=False, on_step=False, on_epoch=True, sync_dist=False, logger=True)
        
        # CRITICAL: Force immediate sync to ensure metrics are available to callbacks
        # This must happen BEFORE callbacks are triggered
        if hasattr(self.trainer, 'callback_metrics'):
            self.trainer.callback_metrics['val/mae'] = true_mae.detach().cpu() if hasattr(true_mae, 'detach') else true_mae
            self.trainer.callback_metrics['val/rmse'] = true_rmse.detach().cpu() if hasattr(true_rmse, 'detach') else true_rmse
            logger.info(f"Forced val/mae={true_mae:.4f} into callback_metrics")
            
        # Also force into logged_metrics for immediate availability
        if hasattr(self.trainer, 'logged_metrics'):
            self.trainer.logged_metrics['val/mae'] = true_mae.detach().cpu() if hasattr(true_mae, 'detach') else true_mae
            self.trainer.logged_metrics['val/rmse'] = true_rmse.detach().cpu() if hasattr(true_rmse, 'detach') else true_rmse
        
        logger.info(f"Validation metrics (Epoch {self.current_epoch}):")
        logger.info(f"  Samples: {len(all_predictions_denorm)}")
        logger.info(f"  MAE (denormalized): {true_mae:.4f} years") 
        logger.info(f"  MAE (normalized): {normalized_mae:.4f} (same scale as training loss)")
        logger.info(f"  RMSE: {true_rmse:.4f} years") 
        logger.info(f"  Correlation: {correlation:.4f}")
        logger.info(f"  R²: {r2:.4f}")
        
        # Clear outputs for next epoch
        self.validation_outputs.clear()



    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizer and learning rate scheduler with separate LRs for encoder and head."""
        # Separate parameters into encoder and head groups
        encoder_params = []
        head_params = []
        
        for name, param in self.named_parameters():
            if 'encoder' in name.lower() or 'backbone' in name.lower():
                encoder_params.append(param)
            else:
                head_params.append(param)
        
        # Create parameter groups with different learning rates
        param_groups = []
        
        if encoder_params:
            param_groups.append({
                'params': encoder_params,
                'lr': self.training_config["encoder_lr"],
                'name': 'encoder'
            })
            logger.info(f"Encoder parameters: {len(encoder_params)} with LR: {self.training_config['encoder_lr']}")
        
        if head_params:
            param_groups.append({
                'params': head_params,
                'lr': self.training_config["base_lr"],
                'name': 'head'
            })
            logger.info(f"Head parameters: {len(head_params)} with LR: {self.training_config['base_lr']}")
        
        # If no parameter separation, use single group
        if not param_groups:
            param_groups = [{'params': self.parameters(), 'lr': self.training_config["learning_rate"]}]
        
        # Optimizer
        if self.training_config["optimizer"] == "adamw":
            optimizer = torch.optim.AdamW(
                param_groups,
                weight_decay=self.training_config["weight_decay"],
                betas=(self.training_config["adam_beta1"], self.training_config["adam_beta2"]),
                eps=self.training_config["adam_epsilon"]
            )
        else:
            optimizer = torch.optim.Adam(
                param_groups,
                weight_decay=self.training_config["weight_decay"]
            )
        
        # Learning rate scheduler
        if self.training_config["lr_scheduler"] == "warmup_cosine_linear":
            # Use custom scheduler
            scheduler = WarmupCosineLinearScheduler(
                optimizer,
                warmup_epochs=self.training_config["lr_warmup_epochs"],
                warmup_start_lr=self.training_config["warmup_start_lr"],
                max_epochs=self.training_config["epochs"],
                min_lr=self.training_config["min_lr"],
                final_min_lr=self.training_config["final_min_lr"],
                cosine_epochs=self.training_config["cosine_epochs"],
                linear_epochs=self.training_config["linear_epochs"]
            )
        elif self.training_config["lr_scheduler"] == "cosine_annealing":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.training_config["epochs"],
                eta_min=self.training_config["min_lr"]
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=self.training_config["epochs"] // 3,
                gamma=0.1
            )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1
            }
        }


def create_kfold_split(
    data_root: str,
    k_folds: int = 5,
    random_seed: int = 42,
    subjects: List[Dict] = None
) -> List[Dict[str, List[str]]]:
    """
    Create k-fold splits for cross-validation.

    Args:
        data_root: Path to data directory
        k_folds: Number of folds
        random_seed: Random seed for reproducibility
        subjects: Optional pre-discovered subjects list

    Returns:
        List of dictionaries with train/val subject IDs for each fold
    """
    # Use provided subjects or discover them
    if subjects is None:
        from preprocessing import discover_subjects
        subjects = discover_subjects(data_root)

    # Extract subject IDs and ages
    subject_ids = []
    ages = []

    for subject in subjects:
        # Handle different subject formats (Yucca vs MONAI)
        if "age" in subject:
            # MONAI format - age is already available
            age = subject["age"]
            subject_id = subject["subject_id"]
            ages.append(age)
            subject_ids.append(subject_id)
        else:
            # Yucca format - load age from label file
            label_path = subject["label_path"]
            
            # Validate label file exists
            if not os.path.exists(label_path):
                logger.warning(f"Skipping subject {subject['subject_id']}: label file not found")
                continue
                
            with open(label_path, 'r') as f:
                content = f.read().strip()
                if not content:  # Empty file
                    logger.warning(f"Skipping subject {subject['subject_id']}: empty label file")
                    continue
                age = float(content)
                ages.append(age)
                subject_ids.append(subject["subject_id"])

    # Handle special cases
    if k_folds == 1:
        # For single fold, use all data for both training and validation
        logger.info("Single fold mode: using all data for both training and validation")
        fold = {
            "train_subjects": subject_ids,
            "val_subjects": subject_ids  # Same data for validation
        }
        return [fold]
    elif len(subject_ids) < k_folds:
        logger.warning(f"Requested {k_folds} folds but only {len(subject_ids)} subjects available. "
                      f"Reducing to {len(subject_ids)} folds.")
        effective_k_folds = len(subject_ids)
    else:
        effective_k_folds = k_folds

    # Create k-fold splits (simplified, no stratification)
    skf = KFold(n_splits=effective_k_folds, shuffle=True, random_state=random_seed)

    folds = []
    for train_idx, val_idx in skf.split(subject_ids):
        fold = {
            "train_subjects": [subject_ids[i] for i in train_idx],
            "val_subjects": [subject_ids[i] for i in val_idx]
        }
        folds.append(fold)

    return folds


def train_single_fold(
    data_root: str,
    fold_idx: int,
    fold_split: Dict[str, List[str]],
    output_dir: str,
    config: Optional[Dict[str, Any]] = None,
    use_pretrained: bool = True,
    additional_callbacks: Optional[List[Callback]] = None,
    data_pipeline: str = "yucca",
    **kwargs
) -> Dict[str, float]:
    """
    Train a single fold.

    Args:
        data_root: Path to data directory
        fold_idx: Fold index
        fold_split: Dictionary with train/val subject IDs
        output_dir: Output directory for this fold
        config: Optional configuration override
        **kwargs: Additional arguments

    Returns:
        Dictionary with fold results
    """
    logger.info(f"Training fold {fold_idx + 1}")

    # Use output directory directly (already fold-specific from train_kfold.py)
    fold_dir = Path(output_dir)
    fold_dir.mkdir(parents=True, exist_ok=True)

    # Create semantic subdirectories for organized output
    models_dir = fold_dir / "models"            # Model checkpoints (best, latest)
    metrics_dir = fold_dir / "metrics"          # Training plots and metrics
    tensorboard_dir = fold_dir / "tensorboard"  # TensorBoard logs  
    visualizations_dir = fold_dir / "visualizations"  # Sample visualizations
    
    # Create all directories
    for directory in [models_dir, metrics_dir, tensorboard_dir, visualizations_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # Create datasets (filter by subjects in this fold)
    train_subjects = fold_split["train_subjects"]
    val_subjects = fold_split["val_subjects"]

    # Create data loaders with proper subject filtering and batch size from config
    batch_size = config["batch_size"] if config else 1

    train_loader = create_data_loader_with_pipeline(
        data_root=data_root,
        batch_size=batch_size,
        num_workers=config["num_workers"] if config else 4,
        split="train",
        shuffle=True,
        config=config,
        subject_filter=train_subjects,  # Filter by fold subjects
        pipeline=data_pipeline
    )

    val_loader = create_data_loader_with_pipeline(
        data_root=data_root,
        batch_size=batch_size,
        num_workers=config["num_workers"] if config else 4,
        split="val",
        shuffle=False,
        config=config,
        subject_filter=val_subjects,  # Filter by fold subjects
        pipeline=data_pipeline
    )

    # Create model
    model = Task3LightningModule(config, use_pretrained=use_pretrained)

    # Setup callbacks with organized directories
    # IMPORTANT: Order matters! CheckpointMetricsCallback should come AFTER other callbacks
    # so that validation metrics are fully logged before checkpoint decisions are made
    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        TrainingMonitorCallback(log_every_n_epochs=config["log_every_n_epochs"] if config else 1),  # Custom training monitoring
        SampleVisualizationCallback(visualizations_dir),  # Sample visualizations in visualizations/
        AgeNormalizationCallback(),  # Age normalization monitoring
        TrainingMetricsPlotCallback(plot_dir=metrics_dir, plot_every_n_epochs=config["plot_every_n_epochs"], smooth_window=10),  # Training plots in metrics/
        CheckpointMetricsCallback(models_dir),  # Model checkpoints in models/ - LAST so metrics are available
    ]

    # Add additional callbacks if provided
    if additional_callbacks:
        callbacks.extend(additional_callbacks)

    # Add early stopping if enabled
    if config["early_stopping"]:
        callbacks.append(EarlyStopping(
            monitor=config["early_stopping_monitor"],
            patience=config["early_stopping_patience"],
            mode=config["early_stopping_mode"]
        ))

    # Setup file logging to training_log.txt - ensure only this fold's logs go to this file
    log_file = fold_dir / "training_log.txt"
    
    # Use context manager to ensure isolated logging for this fold
    with fold_specific_logging(log_file, logger):
        # Setup tensorboard logger with clean directory structure (no double-nesting)
        tensorboard_logger = TensorBoardLogger(
            save_dir=tensorboard_dir,
            name="",  # Empty name to avoid extra nested folders
            version=None  # Avoid version_0 subdirectory
        )

        # Get max epochs from config
        max_epochs = config["epochs"] if config else 100

        # Create trainer (force single GPU, no distributed strategy)
        trainer = L.Trainer(
            max_epochs=max_epochs,
            callbacks=callbacks,
            logger=tensorboard_logger,
            precision=config["precision"],
            accelerator="gpu",
            devices=1,
            gradient_clip_val=config["gradient_clip_val"],
            enable_checkpointing=False,  # Disable Lightning's automatic checkpointing - we use custom CheckpointMetricsCallback
            # Removed log_every_n_steps for epoch-based logging
        )

        # Train model
        trainer.fit(model, train_loader, val_loader)

        # Get best validation metrics
        best_metrics = trainer.callback_metrics

        fold_results = {
            "fold_idx": fold_idx,
            "best_val_mae": float(best_metrics.get("val/mae", float('inf'))),
            "best_val_rmse": float(best_metrics.get("val/rmse", float('inf'))),
            "checkpoint_path": str(models_dir / "best" / "best.ckpt")  # Best checkpoint path in models/
        }

        logger.info(f"Fold {fold_idx + 1} completed - MAE: {fold_results['best_val_mae']:.3f}")
        logger.info(f"   Checkpoint: {fold_results['checkpoint_path']}")

        return fold_results


def train_kfold_cv(
    data_root: str,
    output_dir: str,
    k_folds: int = 5,
    random_seed: int = 42,
    config: Optional[Dict[str, Any]] = None,
    use_pretrained: bool = True
) -> Dict[str, Any]:
    """
    Train using k-fold cross-validation.

    Args:
        data_root: Path to data directory
        output_dir: Output directory for results
        k_folds: Number of folds
        random_seed: Random seed
        config: Optional configuration override

    Returns:
        Dictionary with cross-validation results
    """
    logger.info("Task 3 - K-Fold Cross-Validation Training")
    logger.info("=" * 60)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create k-fold splits
    logger.info(f"Creating {k_folds}-fold splits...")
    fold_splits = create_kfold_split(data_root, k_folds, random_seed)

    fold_results = []
    fold_metrics = {"mae": [], "rmse": []}

    # Train each fold
    for fold_idx, fold_split in enumerate(fold_splits):
        logger.info(f"\nStarting fold {fold_idx + 1}/{k_folds}")
        logger.info(f"   Train subjects: {len(fold_split['train_subjects'])}")
        logger.info(f"   Val subjects: {len(fold_split['val_subjects'])}")

        # Train fold
        fold_result = train_single_fold(
            data_root=data_root,
            fold_idx=fold_idx,
            fold_split=fold_split,
            output_dir=str(output_dir),
            config=config,
            use_pretrained=use_pretrained
        )

        fold_results.append(fold_result)
        fold_metrics["mae"].append(fold_result["best_val_mae"])
        fold_metrics["rmse"].append(fold_result["best_val_rmse"])

    # Compute cross-validation statistics
    cv_results = {
        "fold_results": fold_results,
        "mean_mae": np.mean(fold_metrics["mae"]),
        "std_mae": np.std(fold_metrics["mae"]),
        "mean_rmse": np.mean(fold_metrics["rmse"]),
        "std_rmse": np.std(fold_metrics["rmse"]),
        "k_folds": k_folds,
        "random_seed": random_seed
    }

    # Save results
    results_file = output_dir / "cv_results.json"
    with open(results_file, 'w') as f:
        json.dump(cv_results, f, indent=2, default=str)

    # Print final results
    logger.info("\n" + "=" * 60)
    logger.info("CROSS-VALIDATION RESULTS")
    logger.info("=" * 60)
    logger.info(".3f")
    logger.info(".3f")
    logger.info(".3f")
    logger.info(".3f")
    logger.info(f"Results saved to: {results_file}")

    return cv_results





if __name__ == "__main__":
    # Example usage
    logger.info("Task 3 Training Module")

    # Load configuration
    config = get_task3_config()
    logger.info("Configuration loaded")
    logger.info(f"   K-folds: {config['k_folds']}")
    logger.info(f"   Batch size: {config['batch_size']}")
    logger.info(f"   Epochs: {config['epochs']}")

    logger.info("Training module ready!")
    logger.info("   Use train_kfold_cv() to start training")

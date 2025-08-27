#!/usr/bin/env python3
"""
Task 3 Training Script - Main Training Pipeline

This script provides the main entry point for training Task 3 (Brain Age Regression)
with integrated k-fold cross-validation and TTA.

Usage:
    python train_task3.py --data_root /path/to/data --fold_index 0 --epochs 100
"""

import os
import sys
import argparse
import torch
import lightning as L
from pathlib import Path
from typing import Dict, Any

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Import Task 3 components
from task3.config import get_task3_config, get_task3_hyperparams
from task3.models import create_task3_fusion_model
from task3.data import create_task3_datamodule
from task3.utils import create_task3_kfold_manager
from task3.training import create_task3_trainer, create_task3_callbacks, create_task3_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Task 3 Brain Age Regression Model")
    
    # Data arguments
    parser.add_argument("--data_root", type=str, required=True,
                       help="Root directory containing training data")
    parser.add_argument("--input_format", type=str, default="auto",
                       choices=["auto", "npy", "nii.gz"],
                       help="Input data format (auto-detect if not specified)")
    
    # Training arguments
    parser.add_argument("--fold_index", type=int, default=0,
                       help="Fold index for k-fold cross-validation (0-based)")
    parser.add_argument("--k_folds", type=int, default=5,
                       help="Total number of folds for cross-validation")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Training batch size")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers")
    
    # Model arguments
    parser.add_argument("--patch_size", type=str, default="256,256,32",
                       help="Patch size as comma-separated values (D,H,W)")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    
    # TTA arguments
    parser.add_argument("--tta_enabled", action="store_true", default=True,
                       help="Enable test-time augmentation")
    parser.add_argument("--tta_views", type=int, default=4,
                       help="Number of TTA flip views")
    parser.add_argument("--tta_offsets", type=int, default=2,
                       help="Number of TTA spatial offsets")
    
    # Hardware arguments
    parser.add_argument("--num_devices", type=int, default=1,
                       help="Number of GPUs to use")
    parser.add_argument("--precision", type=str, default="bf16-mixed",
                       choices=["32", "16", "bf16", "bf16-mixed"],
                       help="Training precision")
    
    # Output arguments
    parser.add_argument("--output_dir", type=str, default="./task3_outputs",
                       help="Output directory for checkpoints and logs")
    parser.add_argument("--experiment_name", type=str, default="task3_training",
                       help="Experiment name for logging")
    
    # Other arguments
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--dry_run", action="store_true",
                       help="Run without actual training (validation only)")
    
    return parser.parse_args()


def create_training_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Create training configuration from command line arguments."""
    # Load base configuration
    config = get_task3_config()
    hyperparams = get_task3_hyperparams()
    
    # Override with command line arguments
    config.update({
        "data_root": args.data_root,
        "input_format": args.input_format,
        "fold_index": args.fold_index,
        "k_folds": args.k_folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "patch_size": [int(x) for x in args.patch_size.split(",")],
        "learning_rate": args.learning_rate,
        "tta_enabled": args.tta_enabled,
        "tta_views": args.tta_views,
        "tta_offsets": args.tta_offsets,
        "num_devices": args.num_devices,
        "precision": args.precision,
        "output_dir": args.output_dir,
        "experiment_name": args.experiment_name,
        "random_seed": args.random_seed,
    })
    
    # Update hyperparameters
    hyperparams["TRAINING_HYPERPARAMS"].update({
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
    })
    
    return config, hyperparams


def setup_output_directories(config: Dict[str, Any]) -> Dict[str, str]:
    """Setup output directories for training."""
    output_dir = Path(config["output_dir"])
    experiment_name = config["experiment_name"]
    fold_index = config["fold_index"]
    
    # Create directories
    checkpoint_dir = output_dir / experiment_name / f"fold_{fold_index + 1}" / "checkpoints"
    log_dir = output_dir / experiment_name / f"fold_{fold_index + 1}" / "logs"
    
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Update config
    config["checkpoint_dir"] = str(checkpoint_dir)
    config["log_dir"] = str(log_dir)
    
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "log_dir": str(log_dir)
    }


def main():
    """Main training function."""
    print("🧠 Task 3 Brain Age Regression Training")
    print("=" * 50)
    
    # Parse arguments
    args = parse_args()
    
    # Set random seed
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
        torch.cuda.manual_seed_all(args.random_seed)
    
    # Create configuration
    config, hyperparams = create_training_config(args)
    
    print(f"📋 Configuration:")
    print(f"   Data root: {config['data_root']}")
    print(f"   Input format: {config['input_format']}")
    print(f"   Fold: {args.fold_index + 1}/{args.k_folds}")
    print(f"   Patch size: {config['patch_size']}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   TTA: {'Enabled' if args.tta_enabled else 'Disabled'}")
    print(f"   Devices: {args.num_devices}")
    print(f"   Precision: {args.precision}")
    
    # Setup output directories
    output_paths = setup_output_directories(config)
    print(f"   Checkpoint dir: {output_paths['checkpoint_dir']}")
    print(f"   Log dir: {output_paths['log_dir']}")
    
    # Validate data directory
    if not os.path.exists(config["data_root"]):
        raise FileNotFoundError(f"Data root directory not found: {config['data_root']}")
    
    # Create data module
    print("\n🔧 Setting up data module...")
    datamodule = create_task3_datamodule(
        data_root=config["data_root"],
        patch_size=tuple(config["patch_size"]),
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        k_folds=config["k_folds"],
        fold_index=config["fold_index"],
        input_format=config["input_format"],
        random_seed=config["random_seed"]
    )
    
    # Setup data module
    datamodule.setup(stage="fit")
    
    print(f"✅ Data module setup complete:")
    print(f"   Training samples: {len(datamodule.train_dataset)}")
    print(f"   Validation samples: {len(datamodule.val_dataset)}")
    
    # Create trainer
    print("\n🔧 Setting up trainer...")
    trainer = create_task3_trainer(
        fold_index=config["fold_index"],
        config=config
    )
    
    # Create callbacks
    callbacks = create_task3_callbacks(config)
    print(f"✅ Callbacks created: {len(callbacks)} callbacks")
    
    # Create logger
    logger = create_task3_logger(config, config["fold_index"])
    print(f"✅ Logger created: {logger.name}")
    
    # Check if this is a dry run
    if args.dry_run:
        print("\n🔍 Dry run mode - validation only")
        print("✅ All components created successfully")
        print("   Training pipeline is ready to run")
        return
    
    # Start training
    print("\n🚀 Starting training...")
    
    # Create PyTorch Lightning trainer
    pl_trainer = L.Trainer(
        max_epochs=config["epochs"],
        devices=config["num_devices"],
        precision=config["precision"],
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        val_check_interval=1.0,
        num_sanity_val_steps=0,
        deterministic=True,
        enable_progress_bar=True,
        enable_model_summary=True,
    )
    
    # Train the model
    pl_trainer.fit(trainer, datamodule)
    
    # Validate the model
    print("\n🔍 Running final validation...")
    validation_results = pl_trainer.validate(trainer, datamodule)
    
    print("\n✅ Training completed successfully!")
    print(f"📊 Final validation results:")
    for metric, value in validation_results[0].items():
        print(f"   {metric}: {value:.4f}")
    
    # Save final model
    final_checkpoint_path = Path(output_paths["checkpoint_dir"]) / "final_model.ckpt"
    pl_trainer.save_checkpoint(str(final_checkpoint_path))
    print(f"💾 Final model saved to: {final_checkpoint_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

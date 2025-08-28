#!/usr/bin/env python3
"""
Task 3 Training Script - Compact 5-Fold CV Training

Simple script to train Task 3 model using 5-fold cross-validation.
Usage: python train.py --data_dir /path/to/data --output_dir /path/to/output
"""

import os
import sys
import argparse
from pathlib import Path
import logging

# Add current directory to path to enable imports
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from training import train_kfold_cv, create_kfold_split, train_single_fold
from task3_config import get_task3_config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Task 3 - 5-Fold CV Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing training data"
    )

    # Optional arguments
    parser.add_argument(
        "--output_dir",
        default="./runs/task3_kfold",
        help="Output directory for results and checkpoints"
    )

    parser.add_argument(
        "--save_dir",
        help="Alternative to output_dir for compatibility"
    )

    parser.add_argument(
        "--k_folds",
        type=int,
        default=5,
        help="Number of folds for cross-validation"
    )

    parser.add_argument(
        "--fold_index",
        type=int,
        default=0,
        help="Fold index for single fold training"
    )

    parser.add_argument(
        "--experiment_name",
        default="task3_brain_age",
        help="Experiment name for logging"
    )

    parser.add_argument(
        "--experiment_base",
        help="Base experiment name for multi-fold experiments"
    )

    # Training parameters
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size for training"
    )

    parser.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="Maximum number of training epochs"
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="Learning rate"
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay"
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience"
    )

    parser.add_argument(
        "--use_pretrained",
        action="store_true",
        default=True,
        help="Use pretrained T1/T2 weights"
    )

    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Disable pretrained weights (overrides --use_pretrained)"
    )

    parser.add_argument(
        "--age_normalization",
        action="store_true",
        help="Enable age normalization"
    )

    parser.add_argument(
        "--age_mean",
        type=float,
        default=61.87,
        help="Age normalization mean"
    )

    parser.add_argument(
        "--age_std",
        type=float,
        default=15.09,
        help="Age normalization standard deviation"
    )

    parser.add_argument(
        "--use_tta",
        action="store_true",
        help="Enable test-time augmentation"
    )

    parser.add_argument(
        "--tta_views",
        type=int,
        default=4,
        help="Number of TTA views"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers"
    )

    parser.add_argument(
        "--model_config",
        default="task3_config",
        help="Model configuration name"
    )

    return parser.parse_args()


def main():
    """Main training function."""
    try:
        # Parse arguments
        args = parse_arguments()

        logger.info("🧠 Task 3 - 5-Fold Cross-Validation Training")
        logger.info("=" * 60)

        # Validate data directory
        data_dir = Path(args.data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        # Handle output directory (use save_dir if provided for compatibility)
        if hasattr(args, 'save_dir') and args.save_dir:
            output_dir = Path(args.save_dir)
        else:
            output_dir = Path(args.output_dir)

        # Create experiment-specific directory
        if hasattr(args, 'experiment_base') and args.experiment_base:
            experiment_name = f"{args.experiment_base}_fold{args.fold_index}"
        else:
            experiment_name = args.experiment_name

        output_dir = output_dir / experiment_name
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("📋 Training Configuration:")
        logger.info(f"   Data directory: {data_dir}")
        logger.info(f"   Output directory: {output_dir}")
        logger.info(f"   Experiment: {experiment_name}")
        logger.info(f"   K-folds: {args.k_folds}, Fold index: {args.fold_index}")
        logger.info(f"   Batch size: {getattr(args, 'batch_size', 'default')}")
        logger.info(f"   Max epochs: {getattr(args, 'max_epochs', 'default')}")
        logger.info(f"   Learning rate: {getattr(args, 'learning_rate', 'default')}")

        # Determine whether to use pretrained weights
        use_pretrained = args.use_pretrained and not args.no_pretrained
        logger.info(f"   Use pretrained weights: {use_pretrained}")

        # Create custom configuration based on arguments
        base_config = get_task3_config()
        custom_config = base_config.copy()

        # Override configuration with command line arguments
        if hasattr(args, 'batch_size'):
            custom_config['batch_size'] = args.batch_size
        if hasattr(args, 'max_epochs'):
            custom_config['epochs'] = args.max_epochs
        if hasattr(args, 'learning_rate'):
            custom_config['learning_rate'] = args.learning_rate
        if hasattr(args, 'weight_decay'):
            custom_config['weight_decay'] = args.weight_decay
        if hasattr(args, 'patience'):
            custom_config['patience'] = args.patience
        if hasattr(args, 'age_normalization'):
            custom_config['age_normalization'] = args.age_normalization
        if hasattr(args, 'age_mean'):
            custom_config['age_mean'] = args.age_mean
        if hasattr(args, 'age_std'):
            custom_config['age_std'] = args.age_std
        if hasattr(args, 'use_tta'):
            custom_config['use_tta'] = args.use_tta
        if hasattr(args, 'tta_views'):
            custom_config['tta_views'] = args.tta_views
        if hasattr(args, 'num_workers'):
            custom_config['num_workers'] = args.num_workers

        # Run training
        if args.k_folds == 1:
            # Single fold training
            logger.info("\n🚀 Starting single fold training...")

            fold_splits = create_kfold_split(str(data_dir), args.k_folds)
            fold_result = train_single_fold(
                data_root=str(data_dir),
                fold_idx=args.fold_index,
                fold_split=fold_splits[args.fold_index],
                output_dir=str(output_dir),
                config=custom_config,
                use_pretrained=use_pretrained
            )
            logger.info(f"📊 Fold result: {fold_result}")
        else:
            # Multi-fold cross-validation
            logger.info("\n🚀 Starting cross-validation training...")
            cv_results = train_kfold_cv(
                data_root=str(data_dir),
                output_dir=str(output_dir.parent),
                k_folds=args.k_folds,
                config=custom_config,
                use_pretrained=use_pretrained
            )
            logger.info(f"📊 CV results: {cv_results}")

        logger.info("\n" + "=" * 60)
        logger.info("🎯 TRAINING COMPLETED")
        logger.info("=" * 60)
        logger.info(".3f")
        logger.info(".3f")
        logger.info(f"📁 Results saved to: {output_dir}")

        return 0

    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

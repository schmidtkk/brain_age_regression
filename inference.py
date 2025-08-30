#!/usr/bin/env python3
"""
Task 3 Inference - Compact Inference Pipeline

High-level script for running Task 3 (Brain Age Regression) inference on new data.
Supports both training (.npy) and inference (.nii.gz) formats with consistent processing.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Optional
import logging

from inference_util import (
    InferenceConfig,
    run_inference_on_directory,
    create_inference_report,
    setup_inference_device,
    validate_model_predictions
)
from preprocessing import discover_subjects

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Task 3 - Brain Age Regression Inference with TTA and K-fold Ensemble",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing subject data (.npy or .nii.gz format)"
    )

    # Model selection (mutually exclusive)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--checkpoint_path",
        help="Path to single trained model checkpoint (.ckpt file)"
    )
    model_group.add_argument(
        "--kfold_checkpoint_pattern",
        help="Pattern for k-fold checkpoints (e.g., 'runs/fold_*/checkpoints/best.ckpt')"
    )

    # Optional arguments
    parser.add_argument(
        "--output_path",
        default="inference_results.csv",
        help="Output path for predictions (CSV or JSON)"
    )

    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to run inference on"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size for inference"
    )

    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
        help="GPU ID to use for inference"
    )

    parser.add_argument(
        "--output_format",
        default="csv",
        choices=["csv", "json"],
        help="Output format for results"
    )

    parser.add_argument(
        "--validation_labels",
        help="Path to ground truth labels for validation (optional)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose logging"
    )

    parser.add_argument(
        "--create_report",
        action="store_true",
        help="Create detailed inference report"
    )

    # Test Time Augmentation (TTA) options
    tta_group = parser.add_argument_group("Test Time Augmentation (TTA)")
    tta_group.add_argument(
        "--use_tta",
        action="store_true",
        help="Enable Test Time Augmentation"
    )
    tta_group.add_argument(
        "--tta_flips",
        nargs='+',
        type=int,
        default=[0, 1],
        help="Spatial axes for flip augmentation (0=D, 1=H, 2=W)"
    )
    tta_group.add_argument(
        "--tta_rotations",
        nargs='+',
        type=float,
        default=[0, 5, -5, 10, -10],
        help="Rotation angles in degrees for TTA"
    )
    tta_group.add_argument(
        "--tta_scales",
        nargs='+',
        type=float,
        default=[1.0, 0.95, 1.05],
        help="Scale factors for TTA"
    )
    tta_group.add_argument(
        "--tta_ensemble_mode",
        choices=["mean", "median"],
        default="mean",
        help="Ensemble mode for TTA predictions"
    )

    # K-fold ensemble options
    kfold_group = parser.add_argument_group("K-fold Ensemble")
    kfold_group.add_argument(
        "--kfold_ensemble_mode",
        choices=["mean", "median", "weighted_mean"],
        default="mean",
        help="Ensemble mode for k-fold predictions"
    )
    kfold_group.add_argument(
        "--kfold_weights",
        nargs='+',
        type=float,
        help="Custom weights for k-fold ensemble (only used with weighted_mean)"
    )

    return parser.parse_args()


def validate_inputs(args):
    """Validate input arguments and files."""
    logger.info("Validating inputs...")

    # Check data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Check checkpoint configuration
    if args.checkpoint_path:
        checkpoint_path = Path(args.checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        inference_mode = "single_model"
    elif args.kfold_checkpoint_pattern:
        # Check if pattern matches any files
        from glob import glob
        checkpoint_paths = glob(args.kfold_checkpoint_pattern)
        if not checkpoint_paths:
            raise FileNotFoundError(f"No checkpoints found with pattern: {args.kfold_checkpoint_pattern}")
        inference_mode = f"kfold_ensemble ({len(checkpoint_paths)} models)"
    else:
        raise ValueError("Must specify either --checkpoint_path or --kfold_checkpoint_pattern")

    # Discover subjects
    subjects = discover_subjects(str(data_dir))
    if not subjects:
        raise ValueError(f"No valid subjects found in {data_dir}")

    logger.info(f"Found {len(subjects)} subjects to process")
    logger.info(f"Inference mode: {inference_mode}")

    # Log subject types
    npy_count = sum(1 for s in subjects if s["format"] == "npy")
    nii_count = sum(1 for s in subjects if s["format"] == "nii.gz")

    logger.info(f"   NPY format: {npy_count} subjects")
    logger.info(f"   NII.GZ format: {nii_count} subjects")

    # Log TTA configuration if enabled
    if args.use_tta:
        logger.info("TTA Configuration:")
        logger.info(f"   Flip axes: {args.tta_flips}")
        logger.info(f"   Rotations: {args.tta_rotations}°")
        logger.info(f"   Scales: {args.tta_scales}")
        logger.info(f"   Ensemble mode: {args.tta_ensemble_mode}")

    # Log k-fold configuration if enabled
    if args.kfold_checkpoint_pattern:
        logger.info("K-fold Ensemble Configuration:")
        logger.info(f"   Ensemble mode: {args.kfold_ensemble_mode}")
        if args.kfold_weights:
            logger.info(f"   Custom weights: {args.kfold_weights}")

    # Check validation labels if provided
    if args.validation_labels:
        validation_path = Path(args.validation_labels)
        if not validation_path.exists():
            logger.warning(f"Validation labels file not found: {validation_path}")
        else:
            logger.info(f"Validation labels will be loaded from: {validation_path}")

    return subjects


def load_validation_labels(validation_path: str, subjects: list) -> Optional[dict]:
    """Load validation labels if available."""
    import pandas as pd

    validation_path = Path(validation_path)
    if not validation_path.exists():
        logger.warning(f"Validation labels file not found: {validation_path}")
        return None

    # Load validation data based on file extension
    if validation_path.suffix == '.csv':
        df = pd.read_csv(validation_path)
    elif validation_path.suffix == '.json':
        with open(validation_path, 'r') as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    else:
        # Assume text file with subject_id,age pairs
        df = pd.read_csv(validation_path, sep=r'\s+', header=None, names=['subject_id', 'age'])

    # Validate required columns
    if 'subject_id' not in df.columns or 'age' not in df.columns:
        logger.warning("Validation file missing required columns: subject_id, age")
        return None

    # Create lookup dictionary
    validation_labels = {}
    for _, row in df.iterrows():
        subject_id = str(row['subject_id'])
        age = float(row['age'])
        validation_labels[subject_id] = age

    logger.info(f"Loaded validation labels for {len(validation_labels)} subjects")
    return validation_labels


def main():
    """Main inference function."""
    # Parse arguments
    args = parse_arguments()

    # Set GPU environment if specified
    if hasattr(args, 'gpu_id') and args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    logger.info("Brain Age Regression Inference with TTA and K-fold Ensemble")
    logger.info("=" * 70)

    # Validate inputs
    subjects = validate_inputs(args)

    # Setup device
    device = setup_inference_device(args.device)

    # Create inference configuration
    config = InferenceConfig(
        batch_size=args.batch_size,
        device=device,
        verbose=args.verbose,
        
        # TTA configuration
        use_tta=args.use_tta,
        tta_flips=args.tta_flips,
        tta_rotations=args.tta_rotations,
        tta_scales=args.tta_scales,
        tta_ensemble_mode=args.tta_ensemble_mode,
        
        # K-fold ensemble configuration
        use_kfold_ensemble=bool(args.kfold_checkpoint_pattern),
        kfold_checkpoint_pattern=args.kfold_checkpoint_pattern,
        kfold_ensemble_mode=args.kfold_ensemble_mode,
        kfold_weights=args.kfold_weights
    )

    logger.info("Inference Configuration:")
    logger.info(f"   Device: {device}")
    logger.info(f"   Batch size: {config.batch_size}")
    logger.info(f"   Output format: {args.output_format}")
    
    # Display inference features
    features = []
    if config.use_tta:
        n_variants = 1 + len(config.tta_flips) + len([r for r in config.tta_rotations if r != 0]) + len([s for s in config.tta_scales if s != 1.0])
        features.append(f"TTA ({n_variants} variants)")
    if config.use_kfold_ensemble:
        features.append("K-fold ensemble")
    
    if features:
        logger.info(f"   Features: {' + '.join(features)}")
    else:
        logger.info("   Features: Standard inference")

    # Load validation labels if provided
    validation_labels = None
    if args.validation_labels:
        validation_labels = load_validation_labels(args.validation_labels, subjects)

    # Run inference
    logger.info("\nStarting inference...")
    results_summary = run_inference_on_directory(
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
        config=config,
        kfold_checkpoint_pattern=args.kfold_checkpoint_pattern
    )

    # Validation if labels provided
    validation_metrics = None
    if validation_labels and results_summary.get("processed_subjects"):
        logger.info("\nRunning validation...")

        # Extract predictions and targets for validation subjects
        predictions = []
        targets = []

        for subject_id, pred_age in zip(
            results_summary["processed_subjects"],
            results_summary.get("predictions", [])
        ):
            if subject_id in validation_labels:
                predictions.append(pred_age)
                targets.append(validation_labels[subject_id])

        if predictions and targets:
            import numpy as np
            validation_metrics = validate_model_predictions(
                predictions=np.array(predictions),
                targets=np.array(targets),
                subject_ids=[sid for sid in results_summary["processed_subjects"] if sid in validation_labels]
            )

            logger.info("Validation Results:")
            logger.info(f"   MAE: {validation_metrics['mae']:.3f}")
            logger.info(f"   RMSE: {validation_metrics['rmse']:.3f}")
            logger.info(f"   R2: {validation_metrics['r2']:.3f}")
            logger.info(f"   Correlation: {validation_metrics['correlation']:.3f}")

    # Create detailed report if requested
    if args.create_report:
        report_path = Path(args.output_path).parent / "inference_report.json"
        create_inference_report(
            results_summary=results_summary,
            validation_metrics=validation_metrics,
            output_path=str(report_path)
        )
        logger.info(f"Detailed report saved to: {report_path}")

    # Final summary
    logger.info("\n" + "=" * 70)
    logger.info("INFERENCE COMPLETED")
    logger.info("=" * 70)
    logger.info(f"Total subjects: {results_summary['total_subjects']}")
    logger.info(f"Successfully processed: {results_summary['successful_subjects']}")
    logger.info(f"Failed: {results_summary['failed_subjects']}")

    if results_summary['successful_subjects'] > 0:
        logger.info(f"Mean predicted age: {results_summary.get('mean_age', 0):.2f}")
        
        # Log inference configuration used
        inference_config = results_summary.get('inference_config', {})
        if inference_config.get('use_tta') or inference_config.get('use_kfold_ensemble'):
            logger.info("Enhanced inference features used:")
            if inference_config.get('use_tta'):
                logger.info(f"   TTA: {inference_config['tta_variants']} variants")
            if inference_config.get('use_kfold_ensemble'):
                logger.info(f"   K-fold ensemble: {inference_config['kfold_models']} models")
        
        if args.output_path:
            logger.info(f"Results saved to: {args.output_path}")

    logger.info("Inference completed successfully!")

    return 0


def run_inference_cli():
    """Command line interface for inference."""
    exit_code = main()
    sys.exit(exit_code)


if __name__ == "__main__":
    run_inference_cli()

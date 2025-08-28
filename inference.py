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

from task3.inference_util import (
    InferenceConfig,
    run_inference_on_directory,
    create_inference_report,
    setup_inference_device,
    validate_model_predictions
)
from task3.preprocessing import discover_subjects

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Task 3 - Brain Age Regression Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Directory containing subject data (.npy or .nii.gz format)"
    )

    parser.add_argument(
        "--checkpoint_path",
        required=True,
        help="Path to trained model checkpoint (.ckpt file)"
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
        default=4,
        help="Batch size for inference"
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

    return parser.parse_args()


def validate_inputs(args):
    """Validate input arguments and files."""
    logger.info("🔍 Validating inputs...")

    # Check data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Check checkpoint
    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Discover subjects
    subjects = discover_subjects(str(data_dir))
    if not subjects:
        raise ValueError(f"No valid subjects found in {data_dir}")

    logger.info(f"✅ Found {len(subjects)} subjects to process")

    # Log subject types
    npy_count = sum(1 for s in subjects if s["format"] == "npy")
    nii_count = sum(1 for s in subjects if s["format"] == "nii.gz")

    logger.info(f"   NPY format: {npy_count} subjects")
    logger.info(f"   NII.GZ format: {nii_count} subjects")

    # Check validation labels if provided
    if args.validation_labels:
        validation_path = Path(args.validation_labels)
        if not validation_path.exists():
            logger.warning(f"Validation labels file not found: {validation_path}")
        else:
            logger.info(f"✅ Validation labels will be loaded from: {validation_path}")

    return subjects


def load_validation_labels(validation_path: str, subjects: list) -> Optional[dict]:
    """Load validation labels if available."""
    try:
        import pandas as pd

        # Load validation data
        if validation_path.endswith('.csv'):
            df = pd.read_csv(validation_path)
        elif validation_path.endswith('.json'):
            with open(validation_path, 'r') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        else:
            # Assume text file with subject_id,age pairs
            df = pd.read_csv(validation_path, sep='\s+', header=None, names=['subject_id', 'age'])

        # Create lookup dictionary
        validation_labels = {}
        for _, row in df.iterrows():
            subject_id = str(row['subject_id'])
            age = float(row['age'])
            validation_labels[subject_id] = age

        logger.info(f"✅ Loaded validation labels for {len(validation_labels)} subjects")
        return validation_labels

    except Exception as e:
        logger.warning(f"Failed to load validation labels: {e}")
        return None


def main():
    """Main inference function."""
    try:
        # Parse arguments
        args = parse_arguments()

        logger.info("🧠 Task 3 - Brain Age Regression Inference")
        logger.info("=" * 60)

        # Validate inputs
        subjects = validate_inputs(args)

        # Setup device
        device = setup_inference_device(args.device)

        # Create inference configuration
        config = InferenceConfig(
            batch_size=args.batch_size,
            device=device,
            verbose=args.verbose
        )

        logger.info("📋 Inference Configuration:")
        logger.info(f"   Device: {device}")
        logger.info(f"   Batch size: {config.batch_size}")
        logger.info(f"   Output format: {args.output_format}")

        # Load validation labels if provided
        validation_labels = None
        if args.validation_labels:
            validation_labels = load_validation_labels(args.validation_labels, subjects)

        # Run inference
        logger.info("\n🚀 Starting inference...")
        results_summary = run_inference_on_directory(
            data_dir=args.data_dir,
            checkpoint_path=args.checkpoint_path,
            output_path=args.output_path,
            config=config
        )

        # Validation if labels provided
        validation_metrics = None
        if validation_labels and results_summary.get("processed_subjects"):
            logger.info("\n🔬 Running validation...")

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

                logger.info("📊 Validation Results:")
                logger.info(".3f")
                logger.info(".3f")
                logger.info(".3f")

        # Create detailed report if requested
        if args.create_report:
            report_path = Path(args.output_path).parent / "inference_report.json"
            create_inference_report(
                results_summary=results_summary,
                validation_metrics=validation_metrics,
                output_path=str(report_path)
            )
            logger.info(f"📄 Detailed report saved to: {report_path}")

        # Final summary
        logger.info("\n" + "=" * 60)
        logger.info("🎯 INFERENCE COMPLETED")
        logger.info("=" * 60)
        logger.info(f"✅ Total subjects: {results_summary['total_subjects']}")
        logger.info(f"✅ Successfully processed: {results_summary['successful_subjects']}")
        logger.info(f"❌ Failed: {results_summary['failed_subjects']}")

        if results_summary['successful_subjects'] > 0:
            logger.info(".2f")
            logger.info(f"📁 Results saved to: {args.output_path}")

        logger.info("🎉 Inference completed successfully!")

        return 0

    except Exception as e:
        logger.error(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


def run_inference_cli():
    """Command line interface for inference."""
    exit_code = main()
    sys.exit(exit_code)


if __name__ == "__main__":
    run_inference_cli()

#!/usr/bin/env python3
"""
Enhanced K-Fold Cross-Validation Training Script for Task 3

Features:
- 5-fold cross-validation by default
- Support for both Yucca and MONAI data pipelines
- Comprehensive logging and result tracking
- Checkpoint management for each fold
- Cross-validation statistics and analysis
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List

import torch
import numpy as np
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Task 3 - Enhanced K-Fold Cross-Validation Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Data and output
    parser.add_argument("--data_dir", required=True, help="Training data directory")
    parser.add_argument("--output_dir", default="./runs/kfold_cv", help="Output directory")
    parser.add_argument("--experiment_name", default=None, help="Experiment name (auto-generated if not provided)")

    # K-fold parameters
    parser.add_argument("--k_folds", type=int, default=5, help="Number of folds")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--fold_subset", nargs='+', type=int, default=None,
                       help="Train only specific folds (e.g., --fold_subset 0 1 2)")
    
    # NEW: Enhanced fold selection
    parser.add_argument("--fold", type=int, default=None,
                       help="Train specific fold (0-based). Overrides --fold_subset and --folds")
    parser.add_argument("--folds", type=str, default="all",
                       help="Folds to train: 'all' (default) or comma-separated list '0,1,2'")

    # Training parameters
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--use_pretrained", action="store_true", help="Use pretrained weights")

    # Data pipeline selection
    parser.add_argument("--data_pipeline", choices=["yucca", "monai"], default="yucca",
                       help="Data preprocessing pipeline to use")

    # Model configuration
    parser.add_argument("--single_modality", choices=["T1", "T2"], default=None,
                       help="Use single modality (T1 or T2). If not specified, uses dual modality")

    # System configuration
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")
    parser.add_argument("--accelerator", choices=["auto", "gpu", "cpu"], default="gpu", help="Training accelerator")
    parser.add_argument("--devices", type=int, default=1, help="Number of devices")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use (single GPU)")

    # Advanced options
    parser.add_argument("--early_stopping", action="store_true", help="Enable early stopping")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--save_all_checkpoints", action="store_true", help="Save checkpoints for all epochs")
    parser.add_argument("--dry_run", action="store_true", help="Perform dry run without training")
    parser.add_argument("--resume_from", help="Resume training from existing output directory")

    return parser.parse_args()


def parse_fold_selection(args) -> List[int]:
    """
    Parse fold selection from command line arguments.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        List of fold indices to train
        
    Raises:
        ValueError: If fold indices are out of range
    """
    k_folds = args.k_folds
    
    # Priority: --fold > --folds > --fold_subset
    if args.fold is not None:
        # Single fold specified
        if args.fold < 0 or args.fold >= k_folds:
            raise ValueError(f"Fold {args.fold} out of range [0, {k_folds-1}]")
        return [args.fold]
    
    elif args.folds != "all":
        # Comma-separated fold list
        try:
            folds = [int(f.strip()) for f in args.folds.split(",")]
            for f in folds:
                if f < 0 or f >= k_folds:
                    raise ValueError(f"Fold {f} out of range [0, {k_folds-1}]")
            return sorted(list(set(folds)))  # Remove duplicates and sort
        except ValueError as e:
            if "invalid literal" in str(e):
                raise ValueError(f"Invalid fold specification: '{args.folds}'. Use 'all' or comma-separated integers.")
            raise
    
    elif args.fold_subset is not None:
        # Legacy fold_subset support
        for f in args.fold_subset:
            if f < 0 or f >= k_folds:
                raise ValueError(f"Fold {f} out of range [0, {k_folds-1}]")
        return sorted(args.fold_subset)
    
    else:
        # Default: all folds
        return list(range(k_folds))


def validate_inputs(args):
    """Validate input arguments and setup."""
    logger.info("Validating inputs...")

    # Check data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Check resume directory if specified
    if args.resume_from:
        resume_dir = Path(args.resume_from)
        if not resume_dir.exists():
            raise FileNotFoundError(f"Resume directory not found: {resume_dir}")

    # Validate fold subset
    if args.fold_subset:
        if any(f < 0 or f >= args.k_folds for f in args.fold_subset):
            raise ValueError(f"Fold indices must be between 0 and {args.k_folds-1}")

    logger.info("Input validation passed")


def create_experiment_config(args) -> Dict[str, Any]:
    """Create configuration dictionary from arguments."""
    # Load base configuration
    sys.path.insert(0, str(Path(__file__).parent))
    from task3_config import get_task3_config

    config = get_task3_config()

    # Update with command line arguments
    config.update({
        "k_folds": args.k_folds,
        "random_seed": args.random_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "num_workers": args.num_workers,
        "early_stopping": args.early_stopping,
        "patience": args.patience,
        "data_pipeline": args.data_pipeline,
        "use_pretrained": args.use_pretrained,
        "accelerator": "gpu",
        "devices": 1,
    })

    # Single modality configuration
    if args.single_modality:
        config["use_single_modality"] = True
        config["single_modality"] = args.single_modality
    else:
        config["use_single_modality"] = False

    return config


def setup_output_directory(args) -> Path:
    """Setup output directory structure."""
    # Check if output_dir already looks like a structured experiment directory
    # (contains timestamp and experiment info - likely from train_scripts.sh)
    output_path = Path(args.output_dir)
    output_dir_name = output_path.name
    
    # If the output directory name already contains experiment info (timestamp, pipeline, epochs)
    # then use it directly instead of creating another nested experiment directory
    has_timestamp = any(char.isdigit() for char in output_dir_name) and '_' in output_dir_name
    has_pipeline_info = any(x in output_dir_name.lower() for x in ['yucca', 'monai', 'ep_', 'prod', 'test'])
    
    if has_timestamp and has_pipeline_info and args.experiment_name is None:
        # Use the provided output directory directly (likely from train_scripts.sh)
        logger.info(f"Using pre-structured output directory: {output_path}")
        output_dir = output_path
    else:
        # Generate experiment name if not provided (standalone execution)
        if args.experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            pipeline = args.data_pipeline
            modality = args.single_modality if args.single_modality else "dual"
            args.experiment_name = f"kfold_{args.k_folds}_{pipeline}_{modality}_{timestamp}"

        # Create output directory with experiment name
        output_dir = Path(args.output_dir) / args.experiment_name
        logger.info(f"Creating new experiment directory: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Create semantic subdirectories with clear purpose
    (output_dir / "folds").mkdir(exist_ok=True)        # Individual fold results
    (output_dir / "analysis").mkdir(exist_ok=True)     # Cross-fold analysis and plots
    (output_dir / "logs").mkdir(exist_ok=True)         # Experiment-level logs only
    
    return output_dir


def save_experiment_config(config: Dict[str, Any], output_dir: Path, args):
    """Save experiment configuration."""
    config_data = {
        "arguments": vars(args),
        "config": config,
        "timestamp": datetime.now().isoformat(),
        "command": " ".join(sys.argv)
    }

    config_file = output_dir / "experiment_config.json"
    with open(config_file, 'w') as f:
        json.dump(config_data, f, indent=2, default=str)

    logger.info(f"Experiment configuration saved to: {config_file}")


def discover_and_analyze_data(data_dir: str, data_pipeline: str) -> Dict[str, Any]:
    """Discover and analyze the dataset."""
    logger.info(f"Discovering data using {data_pipeline} pipeline...")

    if data_pipeline == "yucca":
        from preprocessing import discover_subjects
        subjects = discover_subjects(data_dir)
    elif data_pipeline == "monai":
        from monai_preproc import discover_cases
        # Auto-detect labels directory as sibling to preprocessed data
        data_path = Path(data_dir)
        
        # For MONAI pipeline, data_dir should point to parent containing preprocessed/ and labels/
        # Check if data_dir already contains preprocessed/ and labels/ subdirectories
        if (data_path / "preprocessed").exists() and (data_path / "labels").exists():
            preprocessed_path = data_path / "preprocessed"
            labels_path = data_path / "labels"
        else:
            # Assume data_dir is already the preprocessed directory
            preprocessed_path = data_path
            labels_path = data_path.parent / "labels"
            if not labels_path.exists():
                labels_path = None
        
        cases = discover_cases(preprocessed_path, root_labels=labels_path)
        # Convert MONAI format to our standard format
        subjects = []
        for case in cases:
            subject = {
                "subject_id": case["case_id"],
                "format": "nii.gz",
                "t1_path": case.get("t1"),
                "t2_path": case.get("t2"),
                "age": case.get("age")
            }
            subjects.append(subject)
    else:
        raise ValueError(f"Unknown data pipeline: {data_pipeline}")

    if not subjects:
        raise ValueError(f"No subjects found in {data_dir}")

    # Analyze data
    ages = [s.get("age") for s in subjects if s.get("age") is not None]
    
    analysis = {
        "total_subjects": len(subjects),
        "subjects_with_age": len(ages),
        "age_statistics": {
            "mean": float(np.mean(ages)) if ages else None,
            "std": float(np.std(ages)) if ages else None,
            "min": float(np.min(ages)) if ages else None,
            "max": float(np.max(ages)) if ages else None,
        },
        "data_pipeline": data_pipeline,
        "sample_subjects": [s["subject_id"] for s in subjects[:5]]
    }

    logger.info(f"Data analysis:")
    logger.info(f"   Total subjects: {analysis['total_subjects']}")
    logger.info(f"   Subjects with age: {analysis['subjects_with_age']}")
    if ages:
        logger.info(f"   Age range: {analysis['age_statistics']['min']:.1f} - {analysis['age_statistics']['max']:.1f}")
        logger.info(f"   Age mean±std: {analysis['age_statistics']['mean']:.1f}±{analysis['age_statistics']['std']:.1f}")

    return analysis, subjects


def run_kfold_training(
    data_dir: str,
    output_dir: Path,
    config: Dict[str, Any],
    args,
    subjects: List[Dict]
) -> Dict[str, Any]:
    """Run the actual k-fold cross-validation training."""
    logger.info("Starting K-Fold Cross-Validation Training")
    logger.info("=" * 60)

    # Set GPU environment if specified
    if hasattr(args, 'gpu_id') and args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        logger.info(f"Set CUDA_VISIBLE_DEVICES={args.gpu_id}")

    # Import training modules
    from training import train_kfold_cv, create_kfold_split, train_single_fold

    # Determine which folds to train using new fold selection logic
    try:
        folds_to_train = parse_fold_selection(args)
    except ValueError as e:
        logger.error(f"Fold selection error: {e}")
        raise
    
    logger.info(f"Training folds: {folds_to_train} (out of {args.k_folds} total)")

    if args.dry_run:
        logger.info("DRY RUN MODE - No actual training will be performed")
        return {"status": "dry_run", "folds_to_train": folds_to_train}

    # Create fold splits
    logger.info(f"Creating {args.k_folds}-fold splits...")
    fold_splits = create_kfold_split(data_dir, args.k_folds, args.random_seed, subjects)

    # Save fold splits
    splits_file = output_dir / "fold_splits.json"
    with open(splits_file, 'w') as f:
        json.dump(fold_splits, f, indent=2)
    logger.info(f"Fold splits saved to: {splits_file}")

    # Train selected folds
    fold_results = []
    successful_folds = 0

    for fold_idx in folds_to_train:
        logger.info(f"\n{'='*20} FOLD {fold_idx + 1}/{args.k_folds} {'='*20}")
        
        fold_split = fold_splits[fold_idx]
        logger.info(f"Train subjects: {len(fold_split['train_subjects'])}")
        logger.info(f"Val subjects: {len(fold_split['val_subjects'])}")

        try:
            # Train fold
            fold_output_dir = output_dir / "folds" / f"fold_{fold_idx + 1}"
            
            fold_result = train_single_fold(
                data_root=data_dir,
                fold_idx=fold_idx,
                fold_split=fold_split,
                output_dir=str(fold_output_dir),
                config=config,
                use_pretrained=args.use_pretrained,
                data_pipeline=args.data_pipeline
            )

            fold_result["fold_idx"] = fold_idx
            fold_results.append(fold_result)
            successful_folds += 1

            logger.info(f"Fold {fold_idx + 1} completed successfully")
            logger.info(f"   Best validation MAE: {fold_result.get('best_val_mae', 'N/A'):.3f}")

        except Exception as e:
            logger.error(f"Fold {fold_idx + 1} failed: {e}")
            fold_results.append({
                "fold_idx": fold_idx,
                "status": "failed",
                "error": str(e)
            })

    # Compute cross-validation statistics
    successful_results = [r for r in fold_results if r.get("status") != "failed"]
    
    if successful_results:
        maes = [r["best_val_mae"] for r in successful_results if "best_val_mae" in r]
        rmses = [r["best_val_rmse"] for r in successful_results if "best_val_rmse" in r]

        cv_results = {
            "successful_folds": successful_folds,
            "total_folds": len(folds_to_train),
            "fold_results": fold_results,
            "cross_validation_metrics": {
                "mae": {
                    "mean": float(np.mean(maes)) if maes else None,
                    "std": float(np.std(maes)) if maes else None,
                    "values": maes
                },
                "rmse": {
                    "mean": float(np.mean(rmses)) if rmses else None,
                    "std": float(np.std(rmses)) if rmses else None,
                    "values": rmses
                }
            },
            "configuration": {
                "k_folds": args.k_folds,
                "random_seed": args.random_seed,
                "data_pipeline": args.data_pipeline,
                "epochs": args.epochs,
                "batch_size": args.batch_size
            }
        }
    else:
        cv_results = {
            "successful_folds": 0,
            "total_folds": len(folds_to_train),
            "fold_results": fold_results,
            "error": "No folds completed successfully"
        }

    return cv_results


def analyze_and_save_results(cv_results: Dict[str, Any], output_dir: Path, data_analysis: Dict[str, Any]):
    """Analyze and save cross-validation results."""
    logger.info("\nAnalyzing cross-validation results...")

    # Save main results
    results_file = output_dir / "cv_results.json"
    with open(results_file, 'w') as f:
        json.dump(cv_results, f, indent=2, default=str)

    # Create analysis report
    analysis_report = {
        "experiment_summary": {
            "successful_folds": cv_results.get("successful_folds", 0),
            "total_folds": cv_results.get("total_folds", 0),
            "success_rate": cv_results.get("successful_folds", 0) / cv_results.get("total_folds", 1)
        },
        "data_analysis": data_analysis,
        "cross_validation_results": cv_results.get("cross_validation_metrics"),
        "timestamp": datetime.now().isoformat()
    }

    # Save analysis report
    analysis_file = output_dir / "analysis" / "analysis_report.json"
    with open(analysis_file, 'w') as f:
        json.dump(analysis_report, f, indent=2, default=str)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("CROSS-VALIDATION RESULTS SUMMARY")
    logger.info("=" * 60)
    
    if cv_results.get("successful_folds", 0) > 0:
        metrics = cv_results.get("cross_validation_metrics", {})
        mae_stats = metrics.get("mae", {})
        rmse_stats = metrics.get("rmse", {})
        
        if mae_stats.get("mean") is not None:
            logger.info(f"MAE: {mae_stats['mean']:.3f} ± {mae_stats['std']:.3f}")
        if rmse_stats.get("mean") is not None:
            logger.info(f"RMSE: {rmse_stats['mean']:.3f} ± {rmse_stats['std']:.3f}")
    else:
        logger.info("No successful folds to analyze")

    logger.info(f"Successful folds: {cv_results.get('successful_folds', 0)}/{cv_results.get('total_folds', 0)}")
    logger.info(f"Results saved to: {results_file}")
    logger.info(f"Analysis saved to: {analysis_file}")


def main():
    """Main function."""
    logger.info("Enhanced K-Fold Cross-Validation Training")
    logger.info("=" * 60)

    # Parse arguments
    args = parse_arguments()

    # Validate inputs
    validate_inputs(args)

    # Setup output directory
    output_dir = setup_output_directory(args)
    logger.info(f"Output directory: {output_dir}")

    # Create configuration
    config = create_experiment_config(args)

    # Save experiment configuration
    save_experiment_config(config, output_dir, args)

    # Discover and analyze data
    data_analysis, subjects = discover_and_analyze_data(args.data_dir, args.data_pipeline)

    # Save data analysis
    data_analysis_file = output_dir / "data_analysis.json"
    with open(data_analysis_file, 'w') as f:
        json.dump(data_analysis, f, indent=2, default=str)

    # Run k-fold training
    cv_results = run_kfold_training(args.data_dir, output_dir, config, args, subjects)

    # Analyze and save results
    analyze_and_save_results(cv_results, output_dir, data_analysis)

    logger.info("\nK-Fold Cross-Validation Training Completed!")
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

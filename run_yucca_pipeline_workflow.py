#!/usr/bin/env python3
"""
Task 3 - Complete Yucca Pipeline Workflow

This script orchestrates the complete workflow:
1. Train with Yucca pipeline (npy mode) using single modality T2
2. Record train/val case splits for later use
3. Use checkpoint from training for inference sanity check
4. Record all validation outputs for each validation case
5. Compare validation outputs with inference on validation set using Yucca pipeline (niigz mode)
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any
import logging

# Import our workflow modules
from train_yucca_t2_fold1 import train_yucca_t2_fold1
from inference_yucca_comparison import run_yucca_inference_comparison

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_complete_workflow(
    data_dir: str,
    output_dir: str,
    fold_idx: int = 0,
    k_folds: int = 5
) -> Dict[str, Any]:
    """
    Run the complete Yucca pipeline workflow.

    Args:
        data_dir: Path to data directory
        output_dir: Output directory for all results
        fold_idx: Which fold to train (default: 0 for first fold)
        k_folds: Total number of folds

    Returns:
        Dictionary with complete workflow results
    """

    logger.info("Starting Complete Yucca Pipeline Workflow")
    logger.info("=" * 80)
    logger.info("Workflow Steps:")
    logger.info("  1. Train with Yucca pipeline (npy mode) - Single modality T2")
    logger.info("  2. Record train/val case splits")
    logger.info("  3. Record all validation outputs")
    logger.info("  4. Run inference with Yucca pipeline (nii.gz mode)")
    logger.info("  5. Compare validation vs inference results")
    logger.info("=" * 80)

    output_dir = Path(output_dir)
    training_output_dir = output_dir / "training_results"
    inference_output_dir = output_dir / "inference_comparison"

    # Step 1: Train with Yucca pipeline (npy mode)
    logger.info("\nSTEP 1: Training with Yucca Pipeline (NPY Mode)")
    logger.info("-" * 50)

    training_results = train_yucca_t2_fold1(
        data_root=data_dir,
        output_dir=str(training_output_dir),
        fold_idx=fold_idx,
        k_folds=k_folds
    )

    logger.info("Training completed successfully!")

    # Step 2: Run inference comparison
    logger.info("\nSTEP 2: Inference Comparison with Yucca Pipeline (NII.GZ Mode)")
    logger.info("-" * 60)

    comparison_results = run_yucca_inference_comparison(
        data_root=data_dir,
        checkpoint_path=training_results['checkpoint_path'],
        fold_split_info=training_results['fold_split_info'],
        validation_outputs={'predictions': [], 'targets': [], 'subject_ids': []},  # Will be loaded from files
        output_dir=str(inference_output_dir)
    )

    logger.info("Inference comparison completed successfully!")

    # Step 3: Create workflow summary
    workflow_summary = create_workflow_summary(
        training_results,
        comparison_results,
        output_dir
    )

    logger.info("\nWORKFLOW COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)
    logger.info("Summary:")
    logger.info(f"  Training MAE: {training_results['fold_result']['best_val_mae']:.4f}")
    logger.info(f"  Inference MAE: {comparison_results['comparison_stats']['mean_inference_mae']:.4f}")
    logger.info(f"  Prediction Difference: {comparison_results['comparison_stats']['mean_prediction_diff']:.4f}")
    logger.info(f"  Results saved to: {output_dir}")
    logger.info("=" * 80)

    return {
        'training_results': training_results,
        'comparison_results': comparison_results,
        'workflow_summary': workflow_summary,
        'output_dir': str(output_dir)
    }

def create_workflow_summary(
    training_results: Dict[str, Any],
    comparison_results: Dict[str, Any],
    output_dir: Path
) -> Dict[str, Any]:
    """Create a comprehensive workflow summary."""

    summary = {
        'workflow_type': 'Yucca Pipeline Complete Workflow',
        'training_config': {
            'pipeline': 'Yucca (npy mode)',
            'modality': 'Single T2',
            'fold_idx': training_results['fold_split_info']['fold_idx'],
            'k_folds': training_results['fold_split_info']['k_folds']
        },
        'inference_config': {
            'pipeline': 'Yucca (nii.gz mode)',
            'modality': 'Single T2'
        },
        'training_performance': {
            'best_val_mae': training_results['fold_result']['best_val_mae'],
            'best_val_rmse': training_results['fold_result']['best_val_rmse'],
            'checkpoint_path': training_results['checkpoint_path']
        },
        'inference_performance': {
            'mean_inference_mae': comparison_results['comparison_stats']['mean_inference_mae'],
            'mean_train_val_mae': comparison_results['comparison_stats']['mean_train_val_mae']
        },
        'comparison_metrics': {
            'mean_prediction_diff': comparison_results['comparison_stats']['mean_prediction_diff'],
            'std_prediction_diff': comparison_results['comparison_stats']['std_prediction_diff'],
            'max_prediction_diff': comparison_results['comparison_stats']['max_prediction_diff'],
            'correlation': comparison_results['comparison_stats']['correlation_train_val_vs_inference'],
            'num_subjects_compared': comparison_results['comparison_stats']['num_subjects']
        },
        'data_splits': {
            'train_subjects': len(training_results['fold_split_info']['train_subjects']),
            'val_subjects': len(training_results['fold_split_info']['val_subjects']),
            'train_subject_ids': training_results['fold_split_info']['train_subjects'],
            'val_subject_ids': training_results['fold_split_info']['val_subjects']
        },
        'file_paths': {
            'training_output_dir': training_results['validation_outputs_dir'],
            'inference_output_dir': comparison_results['output_dir'],
            'fold_split_info': training_results['split_info_file'],
            'comparison_results': comparison_results['comparison_file'],
            'comparison_stats': comparison_results['stats_file']
        }
    }

    # Save summary to file
    summary_file = output_dir / "workflow_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    # Create human-readable summary report
    report_file = output_dir / "workflow_report.txt"
    create_workflow_report(summary, report_file)

    logger.info(f"📋 Workflow summary saved to: {summary_file}")
    logger.info(f"📄 Workflow report saved to: {report_file}")

    return summary

def create_workflow_report(summary: Dict[str, Any], report_file: Path):
    """Create a human-readable workflow report."""

    with open(report_file, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("TASK 3 - YUCCA PIPELINE COMPLETE WORKFLOW REPORT\n")
        f.write("=" * 100 + "\n\n")

        f.write("WORKFLOW CONFIGURATION:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Training Pipeline: {summary['training_config']['pipeline']}\n")
        f.write(f"Inference Pipeline: {summary['inference_config']['pipeline']}\n")
        f.write(f"Modality: Single {summary['training_config']['modality']}\n")
        f.write(f"Fold: {summary['training_config']['fold_idx'] + 1}/{summary['training_config']['k_folds']}\n\n")

        f.write("PERFORMANCE METRICS:\n")
        f.write("-" * 50 + "\n")
        f.write("Training:\n")
        f.write(".4f")
        f.write(".4f")
        f.write("\nInference:\n")
        f.write(".4f")
        f.write("\n\n")

        f.write("COMPARISON ANALYSIS:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Subjects compared: {summary['comparison_metrics']['num_subjects_compared']}\n")
        f.write(".4f")
        f.write(".4f")
        f.write(".4f")
        f.write(".4f")
        f.write(".4f")
        f.write("\n\n")

        f.write("DATA SPLITS:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Training subjects: {summary['data_splits']['train_subjects']}\n")
        f.write(f"Validation subjects: {summary['data_splits']['val_subjects']}\n\n")

        f.write("KEY FINDINGS:\n")
        f.write("-" * 50 + "\n")

        diff = summary['comparison_metrics']['mean_prediction_diff']
        if diff < 0.1:
            f.write("EXCELLENT CONSISTENCY: Training and inference predictions are highly consistent\n")
        elif diff < 0.5:
            f.write("GOOD CONSISTENCY: Minor differences between training and inference\n")
        else:
            f.write("WARNING: CONSISTENCY ISSUES: Significant differences detected - investigate preprocessing\n")

        mae_diff = abs(summary['training_performance']['best_val_mae'] - summary['inference_performance']['mean_inference_mae'])
        if mae_diff < 0.1:
            f.write("MAE CONSISTENCY: Similar error patterns between training validation and inference\n")
        else:
            f.write("WARNING: MAE INCONSISTENCY: Different error patterns - check preprocessing pipeline\n")

        corr = summary['comparison_metrics']['correlation']
        if corr > 0.95:
            f.write("HIGH CORRELATION: Predictions are strongly correlated between training and inference\n")
        elif corr > 0.90:
            f.write("GOOD CORRELATION: Predictions show reasonable correlation\n")
        else:
            f.write("WARNING: LOW CORRELATION: Investigate potential issues in preprocessing or model consistency\n")

        f.write("\nFILES GENERATED:\n")
        f.write("-" * 50 + "\n")
        f.write(f"Workflow Summary: workflow_summary.json\n")
        f.write(f"Workflow Report: workflow_report.txt\n")
        f.write(f"Fold Split Info: {Path(summary['file_paths']['fold_split_info']).name}\n")
        f.write(f"Comparison Results: {Path(summary['file_paths']['comparison_results']).name}\n")
        f.write(f"Training Outputs: {Path(summary['file_paths']['training_output_dir']).name}/\n")
        f.write(f"Inference Outputs: {Path(summary['file_paths']['inference_output_dir']).name}/\n")

        f.write("\n" + "=" * 100 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Run Complete Yucca Pipeline Workflow")
    parser.add_argument("--data_dir", required=True, help="Data directory path")
    parser.add_argument("--output_dir", default="./yucca_workflow_results", help="Output directory for all results")
    parser.add_argument("--fold_idx", type=int, default=0, help="Fold index (0-based, default: 0 for first fold)")
    parser.add_argument("--k_folds", type=int, default=5, help="Total number of folds")

    args = parser.parse_args()

    # Run the complete workflow
    results = run_complete_workflow(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        fold_idx=args.fold_idx,
        k_folds=args.k_folds
    )

    # Print final summary
    print("\n" + "=" * 100)
    print("COMPLETE WORKFLOW FINISHED SUCCESSFULLY!")
    print("=" * 100)
    print("Results Summary:")
    print(f"  • Training MAE: {results['training_results']['fold_result']['best_val_mae']:.4f}")
    print(f"  • Inference MAE: {results['comparison_results']['comparison_stats']['mean_inference_mae']:.4f}")
    print(f"  • Mean Prediction Difference: {results['comparison_results']['comparison_stats']['mean_prediction_diff']:.4f}")
    print(f"  • Subjects Compared: {results['comparison_results']['comparison_stats']['num_subjects']}")
    print(f"  • All results saved to: {results['output_dir']}")
    print("=" * 100)

if __name__ == "__main__":
    main()


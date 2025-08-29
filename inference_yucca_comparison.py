"""
Inference Yucca Comparison Utility

Compare training validation outputs with inference results using Yucca pipeline.
Ensures consistency between training and inference preprocessing.
"""

import os
import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging

from task3_config import get_task3_config
from model import create_model_with_pretrained_weights
from preprocessing import preprocess_pair_for_inference, discover_subjects
from inference_util import postprocess_predictions

logger = logging.getLogger(__name__)


def load_validation_outputs(validation_dir: str) -> Dict[str, Any]:
    """Load validation outputs from training."""
    validation_dir = Path(validation_dir)
    
    # Look for validation output files
    output_files = list(validation_dir.glob("validation_outputs_*.json"))
    
    if not output_files:
        raise FileNotFoundError(f"No validation output files found in {validation_dir}")
    
    # Load the latest validation outputs
    latest_file = max(output_files, key=lambda x: x.stat().st_mtime)
    
    with open(latest_file, 'r') as f:
        validation_data = json.load(f)
    
    logger.info(f"Loaded validation outputs from {latest_file}")
    return validation_data


def run_inference_on_subjects(
    model: torch.nn.Module,
    subjects: List[Dict[str, str]],
    device: str = "cuda"
) -> Dict[str, float]:
    """Run inference on list of subjects."""
    model.eval()
    predictions = {}
    
    config = get_task3_config()
    target_size = tuple(config["patch_size"])
    
    for subject in subjects:
        subject_id = subject["subject_id"]
        
        if subject["format"] != "nii.gz":
            logger.warning(f"Skipping {subject_id}: not in nii.gz format")
            continue
        
        # Preprocess T1/T2 pair
        t1_data, t2_data = preprocess_pair_for_inference(
            subject["t1_path"], 
            subject["t2_path"]
        )
        
        # Convert to tensors
        t1_tensor = torch.from_numpy(t1_data).float().unsqueeze(0).unsqueeze(0)
        t2_tensor = torch.from_numpy(t2_data).float().unsqueeze(0).unsqueeze(0)
        
        # Run inference
        with torch.no_grad():
            t1_tensor = t1_tensor.to(device)
            t2_tensor = t2_tensor.to(device)
            
            if config.get("use_single_modality", False):
                if config.get("single_modality") == "T2":
                    prediction = model(t2=t2_tensor)
                else:
                    prediction = model(t1=t1_tensor)
            else:
                prediction = model(t1_tensor, t2_tensor)
            
            prediction = prediction.cpu()
        
        # Denormalize prediction
        denormalized = postprocess_predictions(
            prediction, 
            config["age_mean"], 
            config["age_std"]
        )
        
        predictions[subject_id] = float(denormalized[0])
    
    return predictions


def compare_predictions(
    validation_data: Dict[str, Any],
    inference_predictions: Dict[str, float],
    fold_subjects: List[str]
) -> Dict[str, Any]:
    """Compare validation and inference predictions."""
    
    # Extract validation predictions for fold subjects
    val_predictions = []
    val_targets = []
    inf_predictions = []
    matched_subjects = []
    
    # Match subjects between validation and inference
    for subject_id in fold_subjects:
        if subject_id in inference_predictions:
            # Find validation prediction for this subject
            for batch in validation_data:
                if isinstance(batch, dict) and 'subject_ids' in batch:
                    subject_ids = batch['subject_ids']
                    predictions = batch['predictions']
                    targets = batch['targets']
                    
                    if subject_id in subject_ids:
                        idx = subject_ids.index(subject_id)
                        val_predictions.append(predictions[idx])
                        val_targets.append(targets[idx])
                        inf_predictions.append(inference_predictions[subject_id])
                        matched_subjects.append(subject_id)
                        break
    
    if not matched_subjects:
        raise ValueError("No matching subjects found between validation and inference")
    
    # Convert to numpy arrays
    val_predictions = np.array(val_predictions)
    val_targets = np.array(val_targets)
    inf_predictions = np.array(inf_predictions)
    
    # Compute comparison statistics
    prediction_diff = inf_predictions - val_predictions
    
    stats = {
        "num_subjects": len(matched_subjects),
        "matched_subjects": matched_subjects,
        "mean_prediction_diff": float(np.mean(prediction_diff)),
        "std_prediction_diff": float(np.std(prediction_diff)),
        "max_prediction_diff": float(np.max(np.abs(prediction_diff))),
        "correlation_train_val_vs_inference": float(np.corrcoef(val_predictions, inf_predictions)[0, 1]),
        "mean_train_val_mae": float(np.mean(np.abs(val_predictions - val_targets))),
        "mean_inference_mae": float(np.mean(np.abs(inf_predictions - val_targets)))
    }
    
    return stats


def run_yucca_inference_comparison(
    data_root: str,
    checkpoint_path: str,
    fold_split_info: Dict[str, Any],
    validation_outputs: Dict[str, Any],
    output_dir: str
) -> Dict[str, Any]:
    """
    Run complete inference comparison with Yucca pipeline.
    
    Args:
        data_root: Path to raw data directory (nii.gz format)
        checkpoint_path: Path to trained model checkpoint
        fold_split_info: Fold split information from training
        validation_outputs: Validation outputs from training
        output_dir: Output directory for results
    
    Returns:
        Dictionary with comparison results
    """
    logger.info("Starting Yucca inference comparison")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_model_with_pretrained_weights(checkpoint_path, device)
    
    # Discover subjects in raw data directory
    subjects = discover_subjects(data_root)
    nifti_subjects = [s for s in subjects if s["format"] == "nii.gz"]
    
    if not nifti_subjects:
        raise ValueError(f"No NIfTI subjects found in {data_root}")
    
    logger.info(f"Found {len(nifti_subjects)} NIfTI subjects for inference")
    
    # Get validation subjects from fold split
    val_subjects = fold_split_info.get("val_subjects", [])
    
    # Filter subjects to validation set only
    val_nifti_subjects = [s for s in nifti_subjects if s["subject_id"] in val_subjects]
    
    if not val_nifti_subjects:
        raise ValueError("No validation subjects found in NIfTI format")
    
    logger.info(f"Running inference on {len(val_nifti_subjects)} validation subjects")
    
    # Run inference
    inference_predictions = run_inference_on_subjects(model, val_nifti_subjects, device)
    
    # Load validation outputs if not provided
    if not validation_outputs.get("predictions"):
        validation_dir = Path(checkpoint_path).parent / "validation_outputs"
        validation_outputs = load_validation_outputs(str(validation_dir))
    
    # Compare predictions
    comparison_stats = compare_predictions(
        validation_outputs,
        inference_predictions,
        val_subjects
    )
    
    # Save detailed results
    detailed_results = {
        "fold_split_info": fold_split_info,
        "inference_predictions": inference_predictions,
        "comparison_stats": comparison_stats,
        "config": {
            "data_root": str(data_root),
            "checkpoint_path": str(checkpoint_path),
            "device": device,
            "num_validation_subjects": len(val_subjects),
            "num_inference_subjects": len(inference_predictions)
        }
    }
    
    # Save results
    comparison_file = output_dir / "inference_comparison_results.json"
    with open(comparison_file, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    # Save statistics summary
    stats_file = output_dir / "comparison_statistics.json"
    with open(stats_file, 'w') as f:
        json.dump(comparison_stats, f, indent=2)
    
    logger.info(f"Comparison results saved to {comparison_file}")
    logger.info(f"Statistics saved to {stats_file}")
    
    # Return summary
    return {
        "comparison_stats": comparison_stats,
        "output_dir": str(output_dir),
        "comparison_file": str(comparison_file),
        "stats_file": str(stats_file)
    }


def create_comparison_report(
    comparison_results: Dict[str, Any],
    output_path: str
) -> None:
    """Create human-readable comparison report."""
    stats = comparison_results["comparison_stats"]
    
    report_lines = [
        "YUCCA PIPELINE INFERENCE COMPARISON REPORT",
        "=" * 60,
        "",
        "COMPARISON STATISTICS:",
        f"  Subjects compared: {stats['num_subjects']}",
        f"  Mean prediction difference: {stats['mean_prediction_diff']:.4f}",
        f"  Std prediction difference: {stats['std_prediction_diff']:.4f}",
        f"  Max prediction difference: {stats['max_prediction_diff']:.4f}",
        f"  Correlation (train vs inference): {stats['correlation_train_val_vs_inference']:.4f}",
        "",
        "ERROR METRICS:",
        f"  Training validation MAE: {stats['mean_train_val_mae']:.4f}",
        f"  Inference MAE: {stats['mean_inference_mae']:.4f}",
        "",
        "CONSISTENCY ASSESSMENT:",
    ]
    
    # Add consistency assessment
    diff = stats['mean_prediction_diff']
    if abs(diff) < 0.1:
        report_lines.append("  Status: EXCELLENT - High consistency between training and inference")
    elif abs(diff) < 0.5:
        report_lines.append("  Status: GOOD - Minor differences detected")
    else:
        report_lines.append("  Status: WARNING - Significant differences detected")
    
    corr = stats['correlation_train_val_vs_inference']
    if corr > 0.95:
        report_lines.append("  Correlation: EXCELLENT - Very high correlation")
    elif corr > 0.90:
        report_lines.append("  Correlation: GOOD - Strong correlation")
    else:
        report_lines.append("  Correlation: WARNING - Weak correlation detected")
    
    report_lines.extend([
        "",
        "=" * 60
    ])
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Comparison report saved to {output_path}")


def main():
    """Command line interface for inference comparison."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Yucca inference comparison")
    parser.add_argument("--data_root", required=True, help="Raw data directory")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--fold_split", required=True, help="Fold split JSON file")
    parser.add_argument("--output_dir", default="./inference_comparison", help="Output directory")
    
    args = parser.parse_args()
    
    # Load fold split info
    with open(args.fold_split, 'r') as f:
        fold_split_info = json.load(f)
    
    # Run comparison
    results = run_yucca_inference_comparison(
        data_root=args.data_root,
        checkpoint_path=args.checkpoint,
        fold_split_info=fold_split_info,
        validation_outputs={},  # Will be loaded automatically
        output_dir=args.output_dir
    )
    
    # Create report
    report_path = Path(args.output_dir) / "comparison_report.txt"
    create_comparison_report(results, str(report_path))
    
    # Print summary
    stats = results["comparison_stats"]
    print("Inference Comparison Results:")
    print(f"  Subjects: {stats['num_subjects']}")
    print(f"  Mean difference: {stats['mean_prediction_diff']:.4f}")
    print(f"  Correlation: {stats['correlation_train_val_vs_inference']:.4f}")
    print(f"  Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

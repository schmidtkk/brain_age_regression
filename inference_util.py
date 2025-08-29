"""
Task 3 Inference Utilities - Compact Inference Tools

Consolidated module for Task 3 inference utilities, model loading, and preprocessing.
Supports both training (.npy) and inference (.nii.gz) formats with consistent processing.
"""

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
import nibabel as nib
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
import logging

from task3_config import get_task3_config
from preprocessing import load_nifti_pair, preprocess_for_inference, discover_subjects
from model import create_model_with_pretrained_weights

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference processing."""
    batch_size: int = 4
    device: str = "auto"  # "auto", "cuda", "cpu"
    num_workers: int = 4
    pin_memory: bool = True
    target_size: Tuple[int, int, int] = (256, 256, 32)
    age_mean: float = 61.87
    age_std: float = 15.09
    verbose: bool = True


def load_trained_model(
    checkpoint_path: Union[str, Path],
    device: str = "auto"
) -> torch.nn.Module:
    """
    Load trained Task 3 model from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on ("auto", "cuda", "cpu")

    Returns:
        Loaded model in evaluation mode

    Raises:
        FileNotFoundError: If checkpoint doesn't exist
        RuntimeError: If model loading fails
    """
    checkpoint_path = Path(checkpoint_path)

    # Check for empty or invalid paths
    if not checkpoint_path or str(checkpoint_path).strip() == "" or checkpoint_path.is_dir():
        raise FileNotFoundError(f"Invalid checkpoint path: {checkpoint_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Determine device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        # Load checkpoint
        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Create model
        model = create_model_with_pretrained_weights()

        # Load state dict
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()

        logger.info(f"Model loaded successfully on {device}")
        return model

    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


def run_inference_batch(
    model: torch.nn.Module,
    t1_batch: torch.Tensor,
    t2_batch: torch.Tensor,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Run inference on a batch of T1/T2 pairs.

    Args:
        model: Trained Task 3 model
        t1_batch: Batch of T1 volumes [B, 1, D, H, W]
        t2_batch: Batch of T2 volumes [B, 1, D, H, W]
        device: Device to run inference on

    Returns:
        Predicted ages [B]
    """
    model.eval()

    with torch.no_grad():
        # Move to device
        t1_batch = t1_batch.to(device)
        t2_batch = t2_batch.to(device)

        # Run inference
        predictions = model(t1_batch, t2_batch)

        # Move back to CPU
        predictions = predictions.cpu()

    return predictions


def postprocess_predictions(
    predictions: torch.Tensor,
    age_mean: float = 61.87,
    age_std: float = 15.09
) -> np.ndarray:
    """
    Postprocess model predictions by denormalizing ages.

    Args:
        predictions: Raw model predictions
        age_mean: Age normalization mean
        age_std: Age normalization standard deviation

    Returns:
        Denormalized age predictions
    """
    # Convert to numpy
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.numpy()

    # Denormalize: predictions = normalized_age * std + mean
    denormalized = predictions * age_std + age_mean

    return denormalized


def save_results(
    predictions: np.ndarray,
    subject_ids: List[str],
    output_path: Union[str, Path],
    output_format: str = "csv"
) -> None:
    """
    Save inference results to file.

    Args:
        predictions: Age predictions
        subject_ids: Subject identifiers
        output_path: Output file path
        output_format: Output format ("csv", "json")
    """
    output_path = Path(output_path)

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prepare results DataFrame
    results_df = pd.DataFrame({
        "subject_id": subject_ids,
        "predicted_age": predictions.flatten()
    })

    if output_format.lower() == "csv":
        results_df.to_csv(output_path, index=False)
        logger.info(f"Results saved to: {output_path}")

    elif output_format.lower() == "json":
        results_dict = {
            "predictions": results_df.to_dict(orient="records"),
            "summary": {
                "total_subjects": len(predictions),
                "mean_age": float(np.mean(predictions)),
                "std_age": float(np.std(predictions)),
                "min_age": float(np.min(predictions)),
                "max_age": float(np.max(predictions))
            }
        }

        with open(output_path, 'w') as f:
            json.dump(results_dict, f, indent=2)
        logger.info(f"Results saved to: {output_path}")

    else:
        raise ValueError(f"Unsupported output format: {output_format}")


def run_inference_on_subject(
    model: torch.nn.Module,
    subject_data: Dict[str, Any],
    config: InferenceConfig,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Run inference on a single subject.

    Args:
        model: Trained model
        subject_data: Subject data dictionary
        config: Inference configuration
        device: Device to run inference on

    Returns:
        Dictionary with prediction results
    """
    # Load and preprocess data based on format
    if subject_data["format"] == "nii.gz":
        # Validate paths exist
        if not os.path.exists(subject_data["t1_path"]):
            raise FileNotFoundError(f"T1 file not found: {subject_data['t1_path']}")
        if not os.path.exists(subject_data["t2_path"]):
            raise FileNotFoundError(f"T2 file not found: {subject_data['t2_path']}")
            
        # Load NIfTI files
        t1_img, t2_img = load_nifti_pair(
            subject_data["t1_path"],
            subject_data["t2_path"]
        )

        # Preprocess
        t1_processed = preprocess_for_inference(t1_img, config.target_size)
        t2_processed = preprocess_for_inference(t2_img, config.target_size)

    elif subject_data["format"] == "npy":
        # Validate paths exist
        if not os.path.exists(subject_data["t1_path"]):
            raise FileNotFoundError(f"T1 NPY file not found: {subject_data['t1_path']}")
        if not os.path.exists(subject_data["t2_path"]):
            raise FileNotFoundError(f"T2 NPY file not found: {subject_data['t2_path']}")
            
        # Load NPY files
        t1_data = np.load(subject_data["t1_path"])
        t2_data = np.load(subject_data["t2_path"])

        # Apply consistent preprocessing
        from preprocessing import _apply_full_preprocessing
        t1_processed = _apply_full_preprocessing(t1_data, config.target_size)
        t2_processed = _apply_full_preprocessing(t2_data, config.target_size)

    else:
        raise ValueError(f"Unsupported format: {subject_data['format']}")

    # Convert to tensors
    t1_tensor = torch.from_numpy(t1_processed).float().unsqueeze(0).unsqueeze(0)
    t2_tensor = torch.from_numpy(t2_processed).float().unsqueeze(0).unsqueeze(0)

    # Run inference
    predictions = run_inference_batch(model, t1_tensor, t2_tensor, device)

    # Postprocess predictions
    denormalized_predictions = postprocess_predictions(
        predictions, config.age_mean, config.age_std
    )

    return {
        "subject_id": subject_data["subject_id"],
        "predicted_age": float(denormalized_predictions[0]),
        "success": True
    }


def run_inference_on_directory(
    data_dir: Union[str, Path],
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    config: Optional[InferenceConfig] = None
) -> Dict[str, Any]:
    """
    Run inference on all subjects in a directory.

    Args:
        data_dir: Directory containing subject data
        checkpoint_path: Path to trained model checkpoint
        output_path: Output file path
        config: Inference configuration

    Returns:
        Dictionary with results summary
    """
    logger.info("Starting batch inference...")
    logger.info(f"   Data directory: {data_dir}")
    logger.info(f"   Checkpoint: {checkpoint_path}")
    logger.info(f"   Output: {output_path}")

    # Setup configuration
    if config is None:
        config = InferenceConfig()

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if config.device != "auto":
        device = config.device

    # Discover subjects
    subjects = discover_subjects(data_dir)
    if not subjects:
        raise ValueError(f"No valid subjects found in {data_dir}")

    # Load model
    model = load_trained_model(checkpoint_path, device)

    # Process subjects
    all_predictions = []
    all_subject_ids = []
    successful_subjects = 0

    for i, subject_data in enumerate(subjects):
        if config.verbose:
            logger.info(f"Processing subject {i+1}/{len(subjects)}: {subject_data['subject_id']}")

        # Run inference
        result = run_inference_on_subject(model, subject_data, config, device)

        if result["success"]:
            all_predictions.append(result["predicted_age"])
            all_subject_ids.append(result["subject_id"])
            successful_subjects += 1
        else:
            logger.warning(f"Failed to process subject {result['subject_id']}: {result.get('error', 'Unknown error')}")

    # Save results
    if all_predictions:
        all_predictions = np.array(all_predictions)
        save_results(all_predictions, all_subject_ids, output_path)

        # Prepare summary
        summary = {
            "total_subjects": len(subjects),
            "successful_subjects": successful_subjects,
            "failed_subjects": len(subjects) - successful_subjects,
            "mean_age": float(np.mean(all_predictions)),
            "std_age": float(np.std(all_predictions)),
            "min_age": float(np.min(all_predictions)),
            "max_age": float(np.max(all_predictions)),
            "processed_subjects": all_subject_ids
        }
    else:
        summary = {
            "total_subjects": len(subjects),
            "successful_subjects": 0,
            "failed_subjects": len(subjects),
            "error": "No subjects were successfully processed"
        }

    logger.info("Inference completed!")
    logger.info(f"   Processed {successful_subjects}/{len(subjects)} subjects successfully")

    if successful_subjects > 0:
        logger.info(".2f")

    return summary


# =============================================================================
# VALIDATION AND TESTING FUNCTIONS
# =============================================================================

def validate_model_predictions(
    predictions: np.ndarray,
    targets: np.ndarray,
    subject_ids: List[str]
) -> Dict[str, float]:
    """
    Validate model predictions against ground truth.

    Args:
        predictions: Model predictions
        targets: Ground truth values
        subject_ids: Subject identifiers

    Returns:
        Dictionary with validation metrics
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()

    # Calculate metrics
    mae = mean_absolute_error(targets, predictions)
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets, predictions)

    # Calculate correlation
    correlation = np.corrcoef(predictions, targets)[0, 1]

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2),
        "correlation": float(correlation),
        "num_samples": len(predictions)
    }


def create_inference_report(
    results_summary: Dict[str, Any],
    validation_metrics: Optional[Dict[str, float]] = None,
    output_path: Union[str, Path] = "inference_report.json"
) -> None:
    """
    Create a comprehensive inference report.

    Args:
        results_summary: Summary from inference run
        validation_metrics: Validation metrics (if available)
        output_path: Path to save report
    """
    report = {
        "inference_summary": results_summary,
        "validation_metrics": validation_metrics,
        "timestamp": str(pd.Timestamp.now()),
        "config": {
            "target_size": [256, 256, 32],
            "age_normalization": {
                "mean": 61.87,
                "std": 15.09
            }
        }
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Inference report saved to: {output_path}")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def setup_inference_device(device: str = "auto") -> str:
    """Setup and validate inference device."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = "cpu"

    logger.info(f"Using device: {device}")
    return device


def check_model_compatibility(
    model: torch.nn.Module,
    input_shape: Tuple[int, int, int, int, int] = (1, 1, 256, 256, 32)
) -> bool:
    """
    Check if model is compatible with input shape.

    Args:
        model: PyTorch model
        input_shape: Expected input shape (B, C, D, H, W)

    Returns:
        True if compatible, False otherwise
    """
    # Create dummy input
    dummy_input = torch.randn(*input_shape)

    # Run forward pass
    with torch.no_grad():
        output = model(dummy_input, dummy_input)

    logger.info(f"Model compatibility check passed")
    logger.info(f"   Input shape: {dummy_input.shape}")
    logger.info(f"   Output shape: {output.shape}")

    return True


def compute_inference_stats(
    predictions: np.ndarray,
    inference_times: Optional[List[float]] = None
) -> Dict[str, float]:
    """
    Compute inference statistics.

    Args:
        predictions: Model predictions
        inference_times: Inference times (optional)

    Returns:
        Dictionary with inference statistics
    """
    stats = {
        "num_predictions": len(predictions),
        "mean_prediction": float(np.mean(predictions)),
        "std_prediction": float(np.std(predictions)),
        "min_prediction": float(np.min(predictions)),
        "max_prediction": float(np.max(predictions)),
        "median_prediction": float(np.median(predictions))
    }

    if inference_times:
        stats.update({
            "mean_inference_time": float(np.mean(inference_times)),
            "std_inference_time": float(np.std(inference_times)),
            "total_inference_time": float(np.sum(inference_times))
        })

    return stats


if __name__ == "__main__":
    # Test inference utilities
    print("Testing Task 3 Inference Utilities...")

    # Test configuration
    config = InferenceConfig()
    print(f"Created config: batch_size={config.batch_size}, device={config.device}")

    # Test device setup
    device = setup_inference_device()
    print(f"Device setup: {device}")

    print("Inference utilities ready!")

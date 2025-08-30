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
from glob import glob

from task3_config import CONFIG
from config_adapter import load_model_config_from_checkpoint_path
from training import Task3LightningModule
from preprocessing import load_nifti_pair, preprocess_pair_for_inference, discover_subjects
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
    
    # TTA (Test Time Augmentation) configuration
    use_tta: bool = False
    tta_flips: List[int] = None  # Spatial axes to flip [0, 1, 2] for [D, H, W]
    tta_rotations: List[float] = None  # Rotation angles in degrees
    tta_scales: List[float] = None  # Scale factors
    tta_ensemble_mode: str = "mean"  # "mean", "median", "voting"
    
    # K-fold ensembling configuration
    use_kfold_ensemble: bool = False
    kfold_checkpoint_pattern: str = None  # Pattern for k-fold checkpoints
    kfold_ensemble_mode: str = "mean"  # "mean", "median", "weighted_mean"
    kfold_weights: List[float] = None  # Custom weights for each fold
    
    def __post_init__(self):
        """Set default TTA parameters if None."""
        if self.tta_flips is None:
            self.tta_flips = [0, 1]  # Flip along D and H axes
        if self.tta_rotations is None:
            self.tta_rotations = [0, 5, -5, 10, -10]  # Small rotations
        if self.tta_scales is None:
            self.tta_scales = [1.0, 0.95, 1.05]  # Small scale variations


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
        # Load checkpoint using Lightning module (same as verification script)
        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        
        # Try to load with adapted config first (same as verification script)
        try:
            adapted_config = load_model_config_from_checkpoint_path(Path(checkpoint_path))
            model = Task3LightningModule.load_from_checkpoint(
                str(checkpoint_path),
                config=adapted_config,
                strict=False
            )
        except Exception as e:
            logger.warning(f"Failed to load with adapted config: {e}")
            model = Task3LightningModule.load_from_checkpoint(str(checkpoint_path))
        
        model = model.to(device)
        model.eval()

        logger.info(f"Model loaded successfully on {device}")
        return model

    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")


def load_kfold_ensemble_models(
    checkpoint_pattern: str,
    device: str = "auto"
) -> List[torch.nn.Module]:
    """
    Load multiple models for k-fold ensemble inference.
    
    Args:
        checkpoint_pattern: Pattern to find k-fold checkpoints (e.g., "runs/fold_*/checkpoints/best.ckpt")
        device: Device to load models on
        
    Returns:
        List of loaded models
    """
    # Find checkpoint files
    checkpoint_paths = sorted(glob(checkpoint_pattern))
    
    if not checkpoint_paths:
        raise FileNotFoundError(f"No checkpoints found with pattern: {checkpoint_pattern}")
    
    logger.info(f"Loading {len(checkpoint_paths)} models for ensemble:")
    
    models = []
    for i, path in enumerate(checkpoint_paths):
        logger.info(f"   Model {i+1}: {path}")
        model = load_trained_model(path, device)
        models.append(model)
    
    return models


# =============================================================================
# TEST TIME AUGMENTATION (TTA) FUNCTIONS
# =============================================================================

def apply_flip_augmentation(volume: torch.Tensor, axis: int) -> torch.Tensor:
    """Apply flip augmentation to volume."""
    # Add 2 to axis to account for batch and channel dimensions [B, C, D, H, W]
    return torch.flip(volume, dims=[axis + 2])


def apply_rotation_augmentation(volume: torch.Tensor, angle: float, axes: Tuple[int, int] = (3, 4)) -> torch.Tensor:
    """Apply rotation augmentation to volume."""
    # Convert angle to radians
    angle_rad = np.radians(angle)
    
    # Create rotation matrix
    cos_angle = np.cos(angle_rad)
    sin_angle = np.sin(angle_rad)
    
    # Rotation around Z-axis (H-W plane)
    theta = torch.tensor([[cos_angle, -sin_angle, 0],
                         [sin_angle, cos_angle, 0]], dtype=volume.dtype, device=volume.device)
    
    # Expand for batch size
    theta = theta.unsqueeze(0).repeat(volume.size(0), 1, 1)
    
    # Apply rotation for each slice along depth dimension
    rotated_slices = []
    for d in range(volume.size(2)):  # Iterate over depth
        slice_2d = volume[:, :, d:d+1, :, :].squeeze(2)  # [B, C, H, W]
        grid = F.affine_grid(theta, slice_2d.size(), align_corners=False)
        rotated_slice = F.grid_sample(slice_2d, grid, align_corners=False, mode='bilinear', padding_mode='zeros')
        rotated_slices.append(rotated_slice.unsqueeze(2))
    
    return torch.cat(rotated_slices, dim=2)


def apply_scale_augmentation(volume: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply scale augmentation to volume."""
    if scale == 1.0:
        return volume
    
    # Calculate new size
    original_size = volume.shape[2:]  # [D, H, W]
    new_size = [int(dim * scale) for dim in original_size]
    
    # Resize volume
    resized = F.interpolate(volume, size=new_size, mode='trilinear', align_corners=False)
    
    # Crop or pad to original size
    if scale > 1.0:
        # Crop to original size
        d_start = (new_size[0] - original_size[0]) // 2
        h_start = (new_size[1] - original_size[1]) // 2
        w_start = (new_size[2] - original_size[2]) // 2
        
        result = resized[
            :, :,
            d_start:d_start + original_size[0],
            h_start:h_start + original_size[1],
            w_start:w_start + original_size[2]
        ]
    else:
        # Pad to original size
        pad_d = (original_size[0] - new_size[0]) // 2
        pad_h = (original_size[1] - new_size[1]) // 2
        pad_w = (original_size[2] - new_size[2]) // 2
        
        padding = (pad_w, pad_w, pad_h, pad_h, pad_d, pad_d)
        result = F.pad(resized, padding, mode='constant', value=0)
    
    return result


def generate_tta_variants(
    t1_batch: torch.Tensor,
    t2_batch: torch.Tensor,
    config: InferenceConfig
) -> List[Tuple[torch.Tensor, torch.Tensor, str]]:
    """
    Generate Test Time Augmentation variants.
    
    Args:
        t1_batch: T1 volume batch [B, C, D, H, W]
        t2_batch: T2 volume batch [B, C, D, H, W]
        config: Inference configuration with TTA settings
        
    Returns:
        List of (t1_variant, t2_variant, transform_name) tuples
    """
    variants = []
    
    # Original (no augmentation)
    variants.append((t1_batch.clone(), t2_batch.clone(), "original"))
    
    # Flip augmentations
    for axis in config.tta_flips:
        if axis < 3:  # Only apply to spatial dimensions
            t1_flipped = apply_flip_augmentation(t1_batch, axis)
            t2_flipped = apply_flip_augmentation(t2_batch, axis)
            variants.append((t1_flipped, t2_flipped, f"flip_axis_{axis}"))
    
    # Rotation augmentations
    for angle in config.tta_rotations:
        if angle != 0:
            t1_rotated = apply_rotation_augmentation(t1_batch, angle)
            t2_rotated = apply_rotation_augmentation(t2_batch, angle)
            variants.append((t1_rotated, t2_rotated, f"rotation_{angle}deg"))
    
    # Scale augmentations
    for scale in config.tta_scales:
        if scale != 1.0:
            t1_scaled = apply_scale_augmentation(t1_batch, scale)
            t2_scaled = apply_scale_augmentation(t2_batch, scale)
            variants.append((t1_scaled, t2_scaled, f"scale_{scale}"))
    
    logger.info(f"Generated {len(variants)} TTA variants")
    return variants


def ensemble_tta_predictions(
    predictions_list: List[torch.Tensor],
    mode: str = "mean"
) -> torch.Tensor:
    """
    Ensemble multiple TTA predictions.
    
    Args:
        predictions_list: List of prediction tensors
        mode: Ensemble mode ("mean", "median", "voting")
        
    Returns:
        Ensembled predictions
    """
    if len(predictions_list) == 1:
        return predictions_list[0]
    
    # Stack predictions
    all_predictions = torch.stack(predictions_list, dim=0)  # [N_variants, B]
    
    if mode == "mean":
        return torch.mean(all_predictions, dim=0)
    elif mode == "median":
        return torch.median(all_predictions, dim=0)[0]
    elif mode == "voting":
        # For regression, use mean (voting doesn't apply)
        logger.warning("Voting mode not applicable for regression, using mean")
        return torch.mean(all_predictions, dim=0)
    else:
        raise ValueError(f"Unknown ensemble mode: {mode}")


def run_inference_with_tta(
    model: torch.nn.Module,
    t1_batch: torch.Tensor,
    t2_batch: torch.Tensor,
    config: InferenceConfig,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Run inference with Test Time Augmentation.
    
    Args:
        model: Trained model
        t1_batch: T1 volume batch
        t2_batch: T2 volume batch
        config: Inference configuration with TTA settings
        device: Device to run inference on
        
    Returns:
        Ensembled predictions
    """
    if not config.use_tta:
        return run_inference_batch(model, t1_batch, t2_batch, device)
    
    model.eval()
    predictions_list = []
    
    # Generate TTA variants
    variants = generate_tta_variants(t1_batch, t2_batch, config)
    
    with torch.no_grad():
        for t1_variant, t2_variant, transform_name in variants:
            # Move to device
            t1_variant = t1_variant.to(device)
            t2_variant = t2_variant.to(device)
            
            # Run inference
            predictions = model(t1_variant, t2_variant)
            predictions_list.append(predictions.cpu())
            
            if config.verbose:
                logger.debug(f"TTA variant '{transform_name}': {predictions.mean().item():.3f}")
    
    # Ensemble predictions
    ensembled = ensemble_tta_predictions(predictions_list, config.tta_ensemble_mode)
    
    if config.verbose:
        logger.debug(f"TTA ensemble result: {ensembled.mean().item():.3f}")
    
    return ensembled


def run_inference_with_kfold_ensemble(
    models: List[torch.nn.Module],
    t1_batch: torch.Tensor,
    t2_batch: torch.Tensor,
    config: InferenceConfig,
    device: str = "cuda"
) -> torch.Tensor:
    """
    Run inference with k-fold ensemble.
    
    Args:
        models: List of trained models from different folds
        t1_batch: T1 volume batch
        t2_batch: T2 volume batch
        config: Inference configuration
        device: Device to run inference on
        
    Returns:
        Ensembled predictions
    """
    predictions_list = []
    
    for i, model in enumerate(models):
        model.eval()
        
        if config.use_tta:
            # Use TTA for each model
            predictions = run_inference_with_tta(model, t1_batch, t2_batch, config, device)
        else:
            # Regular inference
            predictions = run_inference_batch(model, t1_batch, t2_batch, device)
        
        predictions_list.append(predictions)
        
        if config.verbose:
            logger.debug(f"Model {i+1}/{len(models)}: {predictions.mean().item():.3f}")
    
    # Ensemble k-fold predictions
    if config.kfold_ensemble_mode == "mean":
        ensembled = torch.mean(torch.stack(predictions_list, dim=0), dim=0)
    elif config.kfold_ensemble_mode == "median":
        ensembled = torch.median(torch.stack(predictions_list, dim=0), dim=0)[0]
    elif config.kfold_ensemble_mode == "weighted_mean" and config.kfold_weights:
        weights = torch.tensor(config.kfold_weights, dtype=torch.float32)
        weights = weights / weights.sum()  # Normalize weights
        weighted_predictions = torch.stack(predictions_list, dim=0) * weights.unsqueeze(-1)
        ensembled = torch.sum(weighted_predictions, dim=0)
    else:
        # Default to mean
        ensembled = torch.mean(torch.stack(predictions_list, dim=0), dim=0)
    
    if config.verbose:
        logger.debug(f"K-fold ensemble result: {ensembled.mean().item():.3f}")
    
    return ensembled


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
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    subject_data: Dict[str, Any],
    config: InferenceConfig,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Run inference on a single subject with optional TTA and k-fold ensemble.

    Args:
        model: Trained model or list of models for k-fold ensemble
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
            
        # Load and preprocess NIfTI files as a pair (same as training)
        t1_processed, t2_processed = preprocess_pair_for_inference(
            subject_data["t1_path"],
            subject_data["t2_path"]
        )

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

    # Run inference based on configuration
    if config.use_kfold_ensemble and isinstance(model, list):
        # K-fold ensemble inference
        predictions = run_inference_with_kfold_ensemble(model, t1_tensor, t2_tensor, config, device)
    elif config.use_tta and isinstance(model, torch.nn.Module):
        # TTA inference with single model
        predictions = run_inference_with_tta(model, t1_tensor, t2_tensor, config, device)
    elif isinstance(model, torch.nn.Module):
        # Regular inference with single model
        predictions = run_inference_batch(model, t1_tensor, t2_tensor, device)
    else:
        raise ValueError("Invalid model configuration for inference")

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
    checkpoint_path: Union[str, Path, None] = None,
    output_path: Union[str, Path] = None,
    config: Optional[InferenceConfig] = None,
    kfold_checkpoint_pattern: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run inference on all subjects in a directory with support for TTA and k-fold ensemble.

    Args:
        data_dir: Directory containing subject data
        checkpoint_path: Path to single model checkpoint (mutually exclusive with kfold_checkpoint_pattern)
        output_path: Output file path
        config: Inference configuration
        kfold_checkpoint_pattern: Pattern for k-fold checkpoints (mutually exclusive with checkpoint_path)

    Returns:
        Dictionary with results summary
    """
    logger.info("Starting batch inference...")
    logger.info(f"   Data directory: {data_dir}")
    
    # Validate checkpoint configuration
    if checkpoint_path and kfold_checkpoint_pattern:
        raise ValueError("Cannot specify both checkpoint_path and kfold_checkpoint_pattern")
    if not checkpoint_path and not kfold_checkpoint_pattern:
        raise ValueError("Must specify either checkpoint_path or kfold_checkpoint_pattern")

    # Setup configuration
    if config is None:
        config = InferenceConfig()

    # Update config based on checkpoint configuration
    if kfold_checkpoint_pattern:
        config.use_kfold_ensemble = True
        config.kfold_checkpoint_pattern = kfold_checkpoint_pattern

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if config.device != "auto":
        device = config.device

    # Discover subjects
    subjects = discover_subjects(data_dir)
    if not subjects:
        raise ValueError(f"No valid subjects found in {data_dir}")

    # Load model(s)
    if config.use_kfold_ensemble:
        logger.info(f"   K-fold ensemble: {kfold_checkpoint_pattern}")
        models = load_kfold_ensemble_models(kfold_checkpoint_pattern, device)
        model_info = f"K-fold ensemble ({len(models)} models)"
    else:
        logger.info(f"   Single checkpoint: {checkpoint_path}")
        models = load_trained_model(checkpoint_path, device)
        model_info = "Single model"

    # Log inference configuration
    inference_mode = []
    if config.use_tta:
        inference_mode.append("TTA")
    if config.use_kfold_ensemble:
        inference_mode.append("K-fold ensemble")
    
    if inference_mode:
        logger.info(f"   Inference mode: {' + '.join(inference_mode)}")
    else:
        logger.info("   Inference mode: Standard")

    if output_path:
        logger.info(f"   Output: {output_path}")

    # Process subjects
    all_predictions = []
    all_subject_ids = []
    successful_subjects = 0

    for i, subject_data in enumerate(subjects):
        if config.verbose:
            logger.info(f"Processing subject {i+1}/{len(subjects)}: {subject_data['subject_id']}")

        try:
            # Run inference
            result = run_inference_on_subject(models, subject_data, config, device)

            if result["success"]:
                all_predictions.append(result["predicted_age"])
                all_subject_ids.append(result["subject_id"])
                successful_subjects += 1
            else:
                logger.warning(f"Failed to process subject {result['subject_id']}: {result.get('error', 'Unknown error')}")

        except Exception as e:
            logger.warning(f"Failed to process subject {subject_data['subject_id']}: {str(e)}")

    # Save results
    if all_predictions and output_path:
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
            "processed_subjects": all_subject_ids,
            "model_info": model_info,
            "inference_config": {
                "use_tta": config.use_tta,
                "use_kfold_ensemble": config.use_kfold_ensemble,
                "tta_variants": len(config.tta_flips) + len(config.tta_rotations) + len(config.tta_scales) if config.use_tta else 0,
                "kfold_models": len(models) if config.use_kfold_ensemble else 1
            }
        }
    else:
        summary = {
            "total_subjects": len(subjects),
            "successful_subjects": 0,
            "failed_subjects": len(subjects),
            "error": "No subjects were successfully processed" if not all_predictions else "No output path specified"
        }

    logger.info("Inference completed!")
    logger.info(f"   Processed {successful_subjects}/{len(subjects)} subjects successfully")

    if successful_subjects > 0:
        logger.info(f"   Mean predicted age: {summary.get('mean_age', 0):.2f}")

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

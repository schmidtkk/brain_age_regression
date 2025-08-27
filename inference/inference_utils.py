"""
Task 3 Inference Utilities

Core inference utilities for Task 3 (Brain Age Regression) supporting
both .npy (training) and .nii.gz (deployment) input formats.

Key Features:
- NIfTI file loading and preprocessing
- Automatic data format detection
- Batch processing support
- Memory-efficient inference
- Comprehensive error handling
"""

import sys
import os
from pathlib import Path

# Add workspace root to path for imports BEFORE any other imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import logging
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
import scipy.ndimage

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import Task 3 components
try:
    from task3.config.task3_config import get_task3_config
    from task3.models import create_task3_fusion_model
except ImportError as e:
    logger.error(f"Failed to import Task 3 components: {e}")
    raise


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


def load_nifti_pair(
    t1_path: Union[str, Path],
    t2_path: Union[str, Path]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load T1/T2 NIfTI file pair with fallback to .npy files for consistency.
    
    For consistency with training data, this function first tries to load
    corresponding .npy files if they exist, since the training pipeline
    uses .npy files that have already been preprocessed by yucca.
    
    Args:
        t1_path: Path to T1 NIfTI file
        t2_path: Path to T2 NIfTI file
        
    Returns:
        Tuple of (t1_data, t2_data) as numpy arrays
    """
    t1_path = Path(t1_path)
    t2_path = Path(t2_path)
    
    # Try to find corresponding .npy files first (for consistency with training)
    t1_npy_path = _find_corresponding_npy(t1_path, "T1")
    t2_npy_path = _find_corresponding_npy(t2_path, "T2")
    
    if t1_npy_path and t2_npy_path:
        # Use .npy files for consistency with training pipeline
        logger.info(f"Using .npy files for consistency: {t1_npy_path.name}, {t2_npy_path.name}")
        t1_data = np.load(str(t1_npy_path))
        t2_data = np.load(str(t2_npy_path))
        return t1_data, t2_data
    
    # Fall back to .nii.gz files
    logger.info(f"Using .nii.gz files: {t1_path.name}, {t2_path.name}")
    try:
        # Load NIfTI files
        t1_img = nib.load(str(t1_path))
        t2_img = nib.load(str(t2_path))

        # Extract data
        t1_data = t1_img.get_fdata()
        t2_data = t2_img.get_fdata()

        # Validate data compatibility
        if t1_data.shape != t2_data.shape:
            logger.warning(f"T1 and T2 shapes don't match: T1{t1_data.shape} vs T2{t2_data.shape}")

        logger.info(f"Loaded NIfTI pair: T1{t1_data.shape}, T2{t2_data.shape}")
        return t1_data, t2_data

    except Exception as e:
        raise ValueError(f"Failed to load NIfTI files: {e}")


def _find_corresponding_npy(
    nii_path: Path,
    modality: str
) -> Optional[Path]:
    """
    Find corresponding .npy file for a .nii.gz file.
    
    Args:
        nii_path: Path to .nii.gz file
        modality: Modality ("T1" or "T2")
        
    Returns:
        Path to corresponding .npy file, or None if not found
    """
    # Extract subject ID from .nii.gz path
    # Expected path: /data/weidong/fomo_finetune/fomo-task3/preprocessed/sub_X/ses_1/t1.nii.gz
    if "sub_" in nii_path.name or "sub_" in str(nii_path):
        # Extract subject ID
        path_str = str(nii_path)
        if "sub_" in path_str:
            # Find subject ID
            sub_start = path_str.find("sub_")
            sub_end = path_str.find("/", sub_start)
            if sub_end == -1:
                sub_end = path_str.find("_", sub_start + 4)
            subject_id = path_str[sub_start:sub_end] if sub_end != -1 else path_str[sub_start:]
            
            # Try to find corresponding .npy file
            npy_path = Path("/data/weidong/fomo-finetune/Task003_FOMO3_fusion") / f"FOMO3_{subject_id}" / f"{modality}.npy"
            if npy_path.exists():
                return npy_path
    
    return None


def preprocess_for_inference(
    volume: np.ndarray,
    target_size: Tuple[int, int, int] = (256, 256, 32)
) -> np.ndarray:
    """
    Preprocess volume for inference.
    
    If volume comes from .npy file (already stage 1 preprocessed),
    only resize to target size. If volume comes from .nii.gz file,
    apply full stage 1 preprocessing first.
    
    Args:
        volume: Input volume array
        target_size: Target size (D, H, W)
        
    Returns:
        Preprocessed volume array
    """
    current_size = np.array(volume.shape)
    target_size = np.array(target_size)
    
    # Check if this looks like stage 1 preprocessed data (typical yucca output characteristics)
    # Stage 1 preprocessed data typically has values in 0-1 range and different shape than raw nii.gz
    is_stage1_preprocessed = (
        volume.dtype == np.float32 and
        0.0 <= volume.min() <= 0.5 and  # Min value in lower half
        0.5 <= volume.max() <= 2.0 and  # Max value in reasonable range
        volume.mean() < 0.5  # Mean less than 0.5 (typical for normalized data)
    )
    
    if is_stage1_preprocessed:
        # Volume is already stage 1 preprocessed (from .npy file)
        # Only need to resize to target size
        logger.debug(f"Detected stage 1 preprocessed data, applying resize only")
        processed = _resize_volume_inference(volume, target_size)
    else:
        # Volume is raw .nii.gz data, apply full stage 1 preprocessing
        logger.debug(f"Detected raw data, applying full stage 1 preprocessing")
        processed = _apply_stage1_preprocessing(
            volume, target_size, (0.5078, 0.7917, 6.0000), True
        )
    
    return processed


def _apply_stage1_preprocessing(
    volume: np.ndarray,
    target_size: Tuple[int, int, int],
    target_spacing: Tuple[float, float, float],
    crop_to_nonzero: bool = True
) -> np.ndarray:
    """
    Apply stage 1 preprocessing equivalent to yucca preprocessing.
    
    Args:
        volume: Input volume array
        target_size: Target size (D, H, W)
        target_spacing: Target spacing for resampling
        crop_to_nonzero: Whether to crop to nonzero regions
        
    Returns:
        Stage 1 preprocessed volume
    """
    import scipy.ndimage
    
    # Step 1: Crop to nonzero regions if requested
    if crop_to_nonzero:
        volume = _crop_to_nonzero(volume)
    
    # Step 2: Resample to target spacing
    volume = _resample_to_spacing(volume, target_spacing)
    
    # Step 3: Apply volume-wise z-normalization (yucca style)
    volume = _volume_wise_znorm(volume)
    
    # Step 4: Resize to target size
    volume = _resize_volume_inference(volume, target_size)
    
    return volume


def _crop_to_nonzero(volume: np.ndarray) -> np.ndarray:
    """
    Crop volume to nonzero regions.
    
    Args:
        volume: Input volume array
        
    Returns:
        Cropped volume array
    """
    # Find nonzero regions
    nonzero_mask = volume != 0
    
    if not np.any(nonzero_mask):
        return volume
    
    # Get bounding box of nonzero regions
    nonzero_coords = np.argwhere(nonzero_mask)
    min_coords = nonzero_coords.min(axis=0)
    max_coords = nonzero_coords.max(axis=0)
    
    # Add small padding
    padding = 2
    min_coords = np.maximum(min_coords - padding, 0)
    max_coords = np.minimum(max_coords + padding + 1, np.array(volume.shape))
    
    # Crop volume
    cropped = volume[
        min_coords[0]:max_coords[0],
        min_coords[1]:max_coords[1], 
        min_coords[2]:max_coords[2]
    ]
    
    logger.debug(f"Cropped volume from {volume.shape} to {cropped.shape}")
    return cropped


def _resample_to_spacing(
    volume: np.ndarray, 
    target_spacing: Tuple[float, float, float]
) -> np.ndarray:
    """
    Resample volume to target spacing.
    
    Args:
        volume: Input volume array
        target_spacing: Target spacing (x, y, z)
        
    Returns:
        Resampled volume array
    """
    # Assume input spacing is isotropic 1mm for simplicity
    # In practice, this should use the actual spacing from NIfTI header
    current_spacing = (1.0, 1.0, 1.0)
    
    # Calculate zoom factors
    zoom_factors = np.array(current_spacing) / np.array(target_spacing)
    
    # Resample using spline interpolation
    resampled = scipy.ndimage.zoom(volume, zoom_factors, order=3, mode='nearest')
    
    logger.debug(f"Resampled volume from {volume.shape} to {resampled.shape} with spacing {target_spacing}")
    return resampled


def _volume_wise_znorm(volume: np.ndarray) -> np.ndarray:
    """
    Apply volume-wise z-normalization (equivalent to yucca volume_wise_znorm).
    
    Args:
        volume: Input volume array
        
    Returns:
        Z-score normalized volume array
    """
    # Calculate mean and std of nonzero voxels only
    nonzero_mask = volume != 0
    if not np.any(nonzero_mask):
        return volume
    
    nonzero_values = volume[nonzero_mask]
    mean_val = np.mean(nonzero_values)
    std_val = np.std(nonzero_values)
    
    if std_val > 0:
        normalized = np.zeros_like(volume, dtype=np.float32)
        normalized[nonzero_mask] = (volume[nonzero_mask] - mean_val) / std_val
        return normalized
    else:
        normalized = np.zeros_like(volume, dtype=np.float32)
        normalized[nonzero_mask] = volume[nonzero_mask] - mean_val
        return normalized


def _resize_volume_inference(volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
    """
    Resize volume for inference with cropping/padding to exact target size.

    Args:
        volume: Input volume array
        target_size: Target size (D, H, W)

    Returns:
        Resized volume array
    """
    current_size = np.array(volume.shape)
    target_size = np.array(target_size)

    if np.array_equal(current_size, target_size):
        return volume

    # Calculate zoom factors for resizing
    zoom_factors = target_size.astype(float) / current_size.astype(float)

    # Resize using spline interpolation (order 3 for cubic)
    resized = scipy.ndimage.zoom(volume, zoom_factors, order=3, mode='nearest')

    # Handle any slight size differences due to floating point precision
    actual_size = np.array(resized.shape)
    size_diff = target_size - actual_size

    if np.any(size_diff != 0):
        # Pad or crop to exact target size
        pad_width = []
        crop_slices = []

        for i, diff in enumerate(size_diff):
            if diff > 0:
                # Need to pad
                pad_before = diff // 2
                pad_after = diff - pad_before
                pad_width.append((pad_before, pad_after))
                crop_slices.append(slice(None))
            elif diff < 0:
                # Need to crop
                crop_before = (-diff) // 2
                crop_after = -diff - crop_before
                pad_width.append((0, 0))
                crop_slices.append(slice(crop_before, actual_size[i] - crop_after))
            else:
                pad_width.append((0, 0))
                crop_slices.append(slice(None))

        if np.any(size_diff > 0):
            # Apply padding
            resized = np.pad(resized, pad_width, mode='constant', constant_values=0)

        if np.any(size_diff < 0):
            # Apply cropping
            resized = resized[tuple(crop_slices)]

    logger.debug(f"Resized volume from {current_size} to {resized.shape}")
    return resized


def _zscore_normalize(volume: np.ndarray) -> np.ndarray:
    """Apply z-score normalization."""
    mean_val = np.mean(volume)
    std_val = np.std(volume)
    if std_val > 0:
        return (volume - mean_val) / std_val
    else:
        return volume - mean_val


def _minmax_normalize(volume: np.ndarray) -> np.ndarray:
    """Apply min-max normalization."""
    min_val = np.min(volume)
    max_val = np.max(volume)
    if max_val > min_val:
        return (volume - min_val) / (max_val - min_val)
    else:
        return volume - min_val


def _robust_normalize(volume: np.ndarray) -> np.ndarray:
    """Apply robust normalization using median and IQR."""
    median_val = np.median(volume)
    q75, q25 = np.percentile(volume, [75, 25])
    iqr = q75 - q25
    if iqr > 0:
        return (volume - median_val) / iqr
    else:
        return volume - median_val


def load_trained_model(checkpoint_path: Union[str, Path], device: str = "auto") -> torch.nn.Module:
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
        model = create_task3_fusion_model()

        # Load state dict
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()

        logger.info(f"✅ Model loaded successfully on {device}")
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
        logger.info(f"✅ Results saved to: {output_path}")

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
        logger.info(f"✅ Results saved to: {output_path}")

    else:
        raise ValueError(f"Unsupported output format: {output_format}")


def discover_nifti_subjects(data_dir: Union[str, Path]) -> List[Dict[str, str]]:
    """
    Discover T1/T2 NIfTI file pairs in data directory.

    Args:
        data_dir: Directory containing subject subdirectories

    Returns:
        List of dictionaries with subject_id, t1_path, t2_path
    """
    data_dir = Path(data_dir)
    subjects = []

    # Look for subject directories
    for item in sorted(data_dir.iterdir()):
        if not item.is_dir():
            continue

        subject_id = item.name
        t1_path = item / "T1.nii.gz"
        t2_path = item / "T2.nii.gz"

        if t1_path.exists() and t2_path.exists():
            subjects.append({
                "subject_id": subject_id,
                "t1_path": str(t1_path),
                "t2_path": str(t2_path)
            })
        else:
            logger.warning(f"Missing T1 or T2 file for subject: {subject_id}")

    logger.info(f"Discovered {len(subjects)} subjects with T1/T2 pairs")
    return subjects


def run_inference_on_directory(
    data_dir: Union[str, Path],
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    config: InferenceConfig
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
    logger.info("🚀 Starting batch inference...")
    logger.info(f"   Data directory: {data_dir}")
    logger.info(f"   Checkpoint: {checkpoint_path}")
    logger.info(f"   Output: {output_path}")

    # Discover subjects
    subjects = discover_nifti_subjects(data_dir)
    if not subjects:
        raise ValueError(f"No valid subjects found in {data_dir}")

    # Load model
    model = load_trained_model(checkpoint_path, config.device)

    # Process subjects in batches
    all_predictions = []
    all_subject_ids = []

    for i in range(0, len(subjects), config.batch_size):
        batch_subjects = subjects[i:i + config.batch_size]
        batch_size = len(batch_subjects)

        if config.verbose:
            logger.info(f"Processing batch {i//config.batch_size + 1}: subjects {i+1}-{i+batch_size}")

        # Load and preprocess batch
        t1_batch = []
        t2_batch = []
        batch_subject_ids = []

        for subject in batch_subjects:
            try:
                # Load NIfTI files
                t1_data, t2_data = load_nifti_pair(subject["t1_path"], subject["t2_path"])

                # Preprocess
                t1_processed = preprocess_for_inference(t1_data, config.target_size)
                t2_processed = preprocess_for_inference(t2_data, config.target_size)

                t1_batch.append(t1_processed)
                t2_batch.append(t2_processed)
                batch_subject_ids.append(subject["subject_id"])

            except Exception as e:
                logger.error(f"Failed to process subject {subject['subject_id']}: {e}")
                continue

        if not t1_batch:
            continue

        # Convert to tensors
        t1_batch = torch.stack([torch.from_numpy(x).float().unsqueeze(0) for x in t1_batch])
        t2_batch = torch.stack([torch.from_numpy(x).float().unsqueeze(0) for x in t2_batch])

        # Run inference
        predictions = run_inference_batch(model, t1_batch, t2_batch, config.device)

        # Postprocess predictions
        denormalized_predictions = postprocess_predictions(
            predictions, config.age_mean, config.age_std
        )

        all_predictions.extend(denormalized_predictions)
        all_subject_ids.extend(batch_subject_ids)

    # Save results
    all_predictions = np.array(all_predictions)
    save_results(all_predictions, all_subject_ids, output_path)

    # Prepare summary
    summary = {
        "total_subjects": len(all_predictions),
        "mean_age": float(np.mean(all_predictions)),
        "std_age": float(np.std(all_predictions)),
        "min_age": float(np.min(all_predictions)),
        "max_age": float(np.max(all_predictions)),
        "processed_subjects": all_subject_ids
    }

    logger.info("✅ Inference completed!")
    logger.info(f"   Processed {summary['total_subjects']} subjects")
    logger.info(".2f")
    return summary


# Utility functions for deployment
def create_inference_package(
    checkpoint_path: Union[str, Path],
    output_dir: Union[str, Path],
    include_config: bool = True
) -> None:
    """
    Create a deployment package with model and inference code.

    Args:
        checkpoint_path: Path to trained model
        output_dir: Output directory for package
        include_config: Whether to include configuration files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy model checkpoint
    import shutil
    shutil.copy2(checkpoint_path, output_dir / "model.ckpt")

    # Copy inference code
    inference_src = Path(__file__).parent
    shutil.copytree(inference_src, output_dir / "inference", dirs_exist_ok=True)

    # Copy configuration if requested
    if include_config:
        config_src = Path(__file__).parent.parent / "config"
        if config_src.exists():
            shutil.copytree(config_src, output_dir / "config", dirs_exist_ok=True)

    logger.info(f"✅ Inference package created at: {output_dir}")


if __name__ == "__main__":
    # Test inference utilities
    print("🧠 Testing Task 3 Inference Utilities...")

    # Test configuration
    config = InferenceConfig()
    print(f"✅ Created config: batch_size={config.batch_size}, device={config.device}")

    print("✅ Inference utilities ready!")

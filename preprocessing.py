"""
Task 3 Preprocessing - Compact Data Loading and Processing

Consolidated module for Task 3 data loading, preprocessing, and dataset management.
Supports both training (.npy) and inference (.nii.gz) formats with consistent processing.
"""

import os
import json
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
import scipy.ndimage
import logging
import sys
import re
import random
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from task3_config import get_task3_config, get_data_processing_hyperparams

# MONAI imports (OPTIONAL - only loaded when MONAI preprocessing is enabled)
try:
    from monai.data import Dataset as MONAIDataset, DataLoader as MONAIDataLoader
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
        NormalizeIntensityd, RandAffined, RandFlipd, RandGaussianNoised, RandGaussianSmoothd,
        RandBiasFieldd, EnsureTyped, ConcatItemsd, ResizeWithPadOrCropd
    )
    MONAI_AVAILABLE = True
except ImportError as e:
    print(f"Warning: MONAI not available: {e}")
    print("MONAI preprocessing will not be available. Using Yucca pipeline only.")
    MONAI_AVAILABLE = False

    # Create dummy classes to prevent import errors
    class MONAIDataset:
        pass
    class MONAIDataLoader:
        pass
    class Compose:
        pass

# Import Yucca preprocessing and augmentation - REQUIRED for Task 3 pipeline
from yucca.functional.preprocessing import preprocess_case_for_training_without_label
from yucca.modules.data.augmentation.transforms.cropping_and_padding import CropPad
from yucca.modules.data.augmentation.transforms.formatting import NumpyToTorch

# Update config with MONAI availability
config = get_task3_config()
config["monai_available"] = MONAI_AVAILABLE

# Exact configuration from old pipeline (RESTORED TO MATCH fomo3_fusion.py)
OLD_TASK3_CONFIG = {
    "task_name": "Task003_FOMO3",
    "crop_to_nonzero": True,
    "deep_supervision": False,
    "modalities": ("T1", "T2"),
    "norm_op": "volume_wise_znorm",
    "num_classes": 1,
    "keep_aspect_ratio": True,
    "task_type": "regression",
    "label_extension": ".txt",
    "labels": {"regression": "Age"},
    "target_spacing": [0.5078, 0.7917, 6.0000],
    "target_size": [256, 256, 32],  # CRITICAL: This must be used in Yucca call!
    "patch_size": [256, 256, 32],
}

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Task3Dataset(Dataset):
    """
    Task 3 Dataset for dual-modality T1/T2 brain age regression.

    Supports both .npy (training) and .nii.gz (inference) input formats
    with automatic detection and consistent preprocessing.
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        input_format: Optional[str] = None,  # "auto", "npy", "nii.gz"
        transform: Optional[callable] = None,
        subject_filter: Optional[List[str]] = None,  # List of subject IDs to include
    ):
        """
        Initialize Task 3 dataset.

        Args:
            data_root: Root directory containing data
            split: Data split ("train", "val", "test")
            input_format: Force specific input format ("auto" for detection)
            transform: Optional data augmentation transforms
            subject_filter: List of subject IDs to include (for cross-validation folds)
        """
        super().__init__()

        # Use current configuration (target_size=None)
        self.config = get_task3_config()
        self.processing_config = get_data_processing_hyperparams()

        # Store parameters
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform
        self.input_format = input_format or "auto"
        self.subject_filter = subject_filter

        # Extract key parameters - use EXACT values from old pipeline
        self.patch_size = tuple(self.config["patch_size"])
        self.target_spacing = tuple(self.config["target_spacing"])

        # Initialize Yucca augmentation transforms (EXACT same as dataset_fusion.py)
        self.croppad = CropPad(patch_size=self.patch_size)
        self.to_torch = NumpyToTorch()

        # Initialize data
        self.samples = []
        self._load_data()

        print(f"Task3Dataset initialized: {len(self.samples)} samples, split: {split}")

    def _load_data(self):
        """Load and validate data samples."""
        if not self.data_root.exists():
            raise FileNotFoundError(f"Data root directory not found: {self.data_root}")

        # Detect input format if auto
        if self.input_format == "auto":
            self.input_format = self._detect_input_format()
            if self.input_format != "auto":  # Only print if we actually detected something
                print(f"Auto-detected input format: {self.input_format}")
            else:
                print(f"Auto-detected input format: no files found (empty directory)")

        # Load samples based on detected format
        if self.input_format == "npy":
            self._load_npy_samples()
        elif self.input_format == "nii.gz":
            self._load_nii_samples()
        elif self.input_format == "auto":
            # Empty directory case - no samples to load
            pass
        else:
            raise ValueError(f"Unsupported input format: {self.input_format}")

    def _detect_input_format(self) -> str:
        """Automatically detect the input format."""
        # Check for .npy files first (training format)
        npy_files = list(self.data_root.rglob("*.npy"))
        if npy_files:
            return "npy"

        # Check for .nii.gz files (inference format)
        nii_files = list(self.data_root.rglob("*.nii.gz"))
        if nii_files:
            return "nii.gz"

        # For empty directories, return "auto" to indicate no files found
        # The calling code should handle this gracefully
        return "auto"

    def _load_npy_samples(self):
        """Load samples from .npy format (training data)."""
        subject_dirs = []

        for item in self.data_root.iterdir():
            if item.is_dir():
                t1_file = item / "T1.npy"
                t2_file = item / "T2.npy"
                label_file = item / "label.txt"

                if t1_file.exists() and t2_file.exists() and label_file.exists():
                    subject_dirs.append(item)

        if not subject_dirs:
            raise FileNotFoundError(f"No valid subject directories found in {self.data_root}")

        # Apply subject filtering if specified
        if self.subject_filter is not None:
            subject_dirs = [sd for sd in subject_dirs if sd.name in self.subject_filter]
            if not subject_dirs:
                print(f"WARNING: No subjects match the filter criteria: {self.subject_filter}")
                return

        # Create samples
        for subject_dir in subject_dirs:
            sample = {
                "subject_id": subject_dir.name,
                "t1_path": str(subject_dir / "T1.npy"),
                "t2_path": str(subject_dir / "T2.npy"),
                "label_path": str(subject_dir / "label.txt"),
                "format": "npy"
            }
            self.samples.append(sample)

        print(f"Loaded {len(self.samples)} .npy samples")

    def _load_nii_samples(self):
        """Load samples from .nii.gz format (inference data)."""
        subject_dirs = []

        for item in self.data_root.iterdir():
            if item.is_dir():
                # Look for session subdirectories
                session_dirs = [d for d in item.iterdir() if d.is_dir() and d.name.startswith("ses_")]

                for session_dir in session_dirs:
                    t1_file = None
                    t2_file = None

                    # Look for T1 and T2 files
                    for file in session_dir.iterdir():
                        if file.is_file() and file.suffixes == ['.nii', '.gz']:
                            filename = file.name.lower()
                            if "t1" in filename and "t2" not in filename:
                                t1_file = file
                            elif "t2" in filename and "t1" not in filename:
                                t2_file = file

                    # Check if we have both modalities
                    if t1_file and t2_file:
                        # Look for label file in labels_root directory
                        if hasattr(self, 'labels_root') and self.labels_root:
                            label_file = self.labels_root / item.name / session_dir.name / "label.txt"
                        else:
                            # Fallback to old behavior
                            label_file = item / "label.txt"
                            if not label_file.exists():
                                label_file = session_dir / "label.txt"

                        if label_file.exists():
                            sample = {
                                "subject_id": item.name,
                                "session_id": session_dir.name,
                                "t1_path": str(t1_file),
                                "t2_path": str(t2_file),
                                "label_path": str(label_file),
                                "format": "nii.gz"
                            }
                            subject_dirs.append(sample)

        if not subject_dirs:
            raise FileNotFoundError(f"No valid subject directories found in {self.data_root}")

        # Apply subject filtering if specified
        if self.subject_filter is not None:
            subject_dirs = [sd for sd in subject_dirs if sd["subject_id"] in self.subject_filter]
            if not subject_dirs:
                print(f"WARNING: No subjects match the filter criteria: {self.subject_filter}")
                self.samples = []
                return

        self.samples = subject_dirs
        print(f"Loaded {len(self.samples)} .nii.gz samples")

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample using Yucca augmentation pipeline (EXACT same as dataset_fusion.py)."""
        sample = self.samples[idx]

        # For NIfTI files, apply EXACT Yucca 2-stage pipeline (NIfTI → NPY → input) in memory
        if sample["format"] == "nii.gz":
            # STAGE 1: Apply Yucca Stage 1 preprocessing (equivalent to NPY generation)
            t1_data, t2_data = self._apply_yucca_stage1_preprocessing(
                sample["t1_path"], 
                sample["t2_path"]
            )

        else:
            # For NPY files: Load directly (already preprocessed via Yucca Stage 1)
            t1_data = self._load_modality(sample["t1_path"], sample["format"])
            t2_data = self._load_modality(sample["t2_path"], sample["format"])

            # NPY files are already preprocessed with current configuration
            # With target_size=None, they will have variable shapes - no resizing needed
            # Just use them as-is since they're already properly processed

        # Load label
        label = self._load_label(sample["label_path"])

        # Ensure both modalities are numpy arrays for stacking
        if hasattr(t1_data, 'get_fdata'):  # It's still a nibabel image
            t1_data = t1_data.get_fdata()
        if hasattr(t2_data, 'get_fdata'):  # It's still a nibabel image
            t2_data = t2_data.get_fdata()

        # Create data dict compatible with Yucca augmentation (EXACT same as dataset_fusion.py)
        data_dict = {
            "file_path": str(sample["t1_path"]),  # Use first modality path
            "image": np.stack([t1_data, t2_data], axis=0),  # Stack modalities [2, D, H, W]
            "label": np.array([label], dtype=np.float32),  # Label as array for Yucca compatibility
        }

        # STAGE 2: Apply augmentation presets based on split and config
        metadata = {"foreground_locations": []}
        
        # Get preset from config
        from task3_config import get_task3_config
        config = get_task3_config()
        stage2_preset = config.get("stage2_augmentation_preset", "basic")
        
        if self.split == "train":
            # Training: Apply configured preset or default 'basic' with augmentation
            if stage2_preset == "basic":
                data_dict = self._apply_stage2_basic_preset(data_dict, metadata)
            elif stage2_preset == "none":
                data_dict = self._apply_stage2_none_preset(data_dict, metadata)
            elif stage2_preset == "advanced":
                data_dict = self._apply_stage2_advanced_preset(data_dict, metadata)
            elif stage2_preset == "research":
                data_dict = self._apply_stage2_research_preset(data_dict, metadata)
            else:
                # Default to basic if unknown preset
                data_dict = self._apply_stage2_basic_preset(data_dict, metadata)
        else:
            # Validation/Inference: Always apply 'none' preset (deterministic, no augmentation)  
            data_dict = self._apply_stage2_none_preset(data_dict, metadata)

        # Convert to torch tensors manually for regression
        import torch
        data_dict["image"] = torch.from_numpy(data_dict["image"]).float()
        data_dict["label"] = torch.tensor(data_dict["label"], dtype=torch.float32)

        # Check if single modality mode
        from task3_config import get_task3_config
        config = get_task3_config()
        use_single_modality = config["use_single_modality"]
        single_modality = config["single_modality"]

        if use_single_modality:
            # ✅ Single modality mode: Applied AFTER joint preprocessing
            # This ensures spatial consistency while providing T2-only functionality
            if single_modality == "T2" and data_dict["image"].shape[0] >= 2:
                t2_tensor = data_dict["image"][1:2]  # [1, D, H, W]
                dummy_tensor = torch.zeros_like(t2_tensor)
                t1_tensor = dummy_tensor
            elif single_modality == "T1" and data_dict["image"].shape[0] >= 1:
                t1_tensor = data_dict["image"][0:1]  # [1, D, H, W]
                dummy_tensor = torch.zeros_like(t1_tensor)
                t2_tensor = dummy_tensor
            else:
                raise ValueError(f"Unsupported single modality: {single_modality} or insufficient modalities in data")

            label_tensor = data_dict["label"]

            return {
                "t1": t1_tensor,
                "t2": t2_tensor,
                "label": label_tensor,
                "subject_id": sample["subject_id"],
                "format": sample["format"]
            }
        else:
            # Dual modality mode - extract both modalities
            if data_dict["image"].ndim == 4 and data_dict["image"].shape[0] >= 2:
                t1_tensor = data_dict["image"][0:1]  # [1, D, H, W]
                t2_tensor = data_dict["image"][1:2]  # [1, D, H, W]
            else:
                raise ValueError(f"Unexpected image shape: {data_dict['image'].shape}. Expected 4D tensor with at least 2 modalities.")

            label_tensor = data_dict["label"]

            return {
                "t1": t1_tensor,
                "t2": t2_tensor,
                "label": label_tensor,
                "subject_id": sample["subject_id"],
                "format": sample["format"]
            }

    def _load_modality(self, file_path: str, format_type: str) -> np.ndarray:
        """Load modality data from file."""
        if format_type == "npy":
            return np.load(file_path)
        elif format_type == "nii.gz":
            # Return nibabel image directly to preserve metadata for Yucca
            img = nib.load(file_path)
            return img  # Return the nibabel image, not just the data
        else:
            raise ValueError(f"Unsupported format: {format_type}")

    def _load_label(self, label_path: str) -> float:
        """Load age label from file and normalize it."""
        with open(label_path, 'r') as f:
            label_text = f.read().strip()
            raw_age = float(label_text)

        # Normalize age using the same parameters as training
        from task3_config import normalize_age
        normalized_age = normalize_age(raw_age)
        return normalized_age

    def _preprocess_volume_yucca_only(self, volume, format_type: str) -> np.ndarray:
        """Apply Yucca preprocessing EXACTLY like original fomo3_fusion.py."""
        if format_type == "nii.gz":
            # Volume is already a nibabel image, use it directly
            # Use EXACT same parameters as original fomo3_fusion.py
            main_config = get_task3_config()
            
            preprocessed_images, _ = preprocess_case_for_training_without_label(
                images=[volume],  # Use the nibabel image directly
                normalization_operation=["volume_wise_znorm"],
                allow_missing_modalities=False,  # CRITICAL: Match original exactly!
                crop_to_nonzero=main_config["crop_to_nonzero"],
                target_spacing=main_config.get("target_spacing", None),
                target_size=main_config.get("target_size", None)  # CRITICAL: Match original exactly!
            )

            # Normalize return type
            if isinstance(preprocessed_images, list):
                preprocessed_images = np.stack(preprocessed_images, axis=0)
            if isinstance(preprocessed_images, np.ndarray) and preprocessed_images.ndim == 3:
                preprocessed_images = preprocessed_images[None, ...]

            return preprocessed_images
        elif format_type == "npy":
            # NPY files are already preprocessed with Yucca Stage 1, return as-is
            return volume
        else:
            raise ValueError(f"Unsupported format: {format_type}")

    def _resize_to_target(self, volume: np.ndarray) -> np.ndarray:
        """Resize volume to target size if needed (for NPY files that might have slight size differences)."""
        # With target_size=None, we don't resize to a fixed target
        # Just return the volume as-is
        config = get_task3_config()
        target_size = config.get("target_size")
        
        if target_size is None:
            # No fixed target size, return as-is
            return volume
            
        target_size = tuple(target_size)
        current_size = volume.shape
        
        if current_size == target_size:
            return volume
        
        # Simple resize using interpolation for small differences
        from scipy.ndimage import zoom
        
        # Calculate zoom factors
        zoom_factors = [target_size[i] / current_size[i] for i in range(3)]
        
        # Apply zoom
        resized = zoom(volume, zoom_factors, order=1)  # Linear interpolation
        
        return resized.astype(volume.dtype)

    def _apply_yucca_stage1_preprocessing(self, t1_path: str, t2_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply EXACT Yucca Stage 1 preprocessing to NIfTI files (equivalent to NPY generation).
        
        This method replicates the exact same preprocessing pipeline that generates NPY files
        from NIfTI files, but does it in memory without writing to disk.
        
        Stage 1 includes:
        - Loading NIfTI files
        - Spatial preprocessing (resampling, cropping)
        - Intensity normalization (volume-wise z-norm)
        - Saving to NPY format (simulated in memory)
        
        Returns:
            Tuple of (t1_data, t2_data) as numpy arrays, equivalent to loading NPY files
        """
        import nibabel as nib
        import numpy as np
        from yucca.functional.preprocessing import preprocess_case_for_training_without_label
        
        # Load nibabel images directly (same as original pipeline)
        t1_img = nib.load(t1_path)
        t2_img = nib.load(t2_path)
        
        # Get main config with EXACT same parameters as NPY generation
        main_config = get_task3_config()
        
        # Apply EXACT same Yucca Stage 1 preprocessing as NPY generation pipeline
        preprocessed_images, _ = preprocess_case_for_training_without_label(
            images=[t1_img, t2_img],  # ✅ JOINT preprocessing for spatial consistency
            normalization_operation=["volume_wise_znorm", "volume_wise_znorm"],
            allow_missing_modalities=False,  # CRITICAL: Match NPY generation exactly!
            crop_to_nonzero=main_config["crop_to_nonzero"],
            target_spacing=main_config.get("target_spacing", None),
            target_size=main_config.get("target_size", None)  # CRITICAL: Match NPY generation exactly!
        )
        
        # Extract individual modalities (same as NPY loading)
        if isinstance(preprocessed_images, list):
            t1_data = preprocessed_images[0]
            t2_data = preprocessed_images[1]
        else:
            # If returned as array, extract first two modalities
            t1_data = preprocessed_images[0]
            t2_data = preprocessed_images[1]
        
        # Ensure data are numpy arrays (simulate NPY file loading)
        if hasattr(t1_data, 'get_fdata'):  # It's still a nibabel image
            t1_data = t1_data.get_fdata().astype(np.float32)
        else:
            t1_data = np.array(t1_data, dtype=np.float32)
            
        if hasattr(t2_data, 'get_fdata'):  # It's still a nibabel image
            t2_data = t2_data.get_fdata().astype(np.float32)
        else:
            t2_data = np.array(t2_data, dtype=np.float32)
        
        return t1_data, t2_data

    def _apply_stage2_basic_preset(self, data_dict: Dict, metadata: Dict) -> Dict:
        """
        Apply Stage 2 'basic' preset: crop/pad + light augmentation based on research best practices.
        
        Based on "Brain Age Prediction of Children Using Routine Brain MR Images via Deep Learning" (2020)
        and other state-of-the-art papers. Conservative approach for brain age regression.
        """
        from yucca.modules.data.augmentation.transforms.cropping_and_padding import CropPad
        from yucca.modules.data.augmentation.transforms import Spatial as SpatialTransform
        from yucca.modules.data.augmentation.transforms import Gamma, AdditiveNoise, BiasField
        from task3_config import get_task3_config
        
        config = get_task3_config()
        patch_size = config["patch_size"]  # [256, 256, 32]
        
        # Step 1: Separate label from spatial transforms (regression task)
        original_label = data_dict["label"]
        data_dict["label"] = None  # Remove label from spatial processing
        
        # Step 2: Apply crop/pad to ensure consistent size (CRITICAL for DataLoader)
        croppad = CropPad(patch_size=patch_size)
        data_dict = croppad(data_dict, metadata)
        
        # Step 3: Apply research-based augmentation pipeline
        # 3.1 Spatial augmentation (conservative for thick slices + brain age regression)
        spatial_transform = SpatialTransform(
            patch_size=patch_size,
            data_key='image',
            label_key='label',
            crop=False,
            cval='min',
            order=3,
            clip_to_input_range=True,
            random_crop=False,
            # Conservative elastic deformation for brain age regression
            p_deform_per_sample=0.15,  # 15% probability (conservative)
            deform_sigma=(12, 18),     # Smaller deformation
            deform_alpha=(150, 300),   # Conservative alpha
            # Rotation parameters optimized for brain age regression
            p_rot_per_sample=0.5,      # 50% probability
            p_rot_per_axis=0.6,        # 60% chance per axis
            x_rot_in_degrees=(-12.0, 12.0),  # Sagittal rotation
            y_rot_in_degrees=(-12.0, 12.0),  # Coronal rotation  
            z_rot_in_degrees=(-8.0, 8.0),    # Conservative axial (thick slices)
            # Scaling parameters from literature
            p_scale_per_sample=0.4,    # 40% probability
            scale_factor=(0.88, 1.12), # Conservative scaling range
            skip_label=True
        )
        data_dict = spatial_transform(data_dict)
        
        # 3.2 Intensity augmentation pipeline (research-based)
        import random
        
        # Gamma correction (from literature: 0.85-1.15)
        if random.random() < 0.4:  # 40% probability
            gamma_transform = Gamma(
                data_key='image',
                gamma_range=(0.88, 1.12),  # Conservative range
                p_invert_image=0.0,        # No inversion for brain age
                per_channel=True,
                clip_to_input_range=True
            )
            data_dict = gamma_transform(data_dict)
        
        # Additive noise (conservative for brain age regression)
        if random.random() < 0.3:  # 30% probability
            noise_transform = AdditiveNoise(
                data_key='image',
                mean=(0.0, 0.0),           # Zero mean
                sigma=(0.01, 0.05),        # Conservative noise variance
                clip_to_input_range=True
            )
            data_dict = noise_transform(data_dict)
        
        # Bias field simulation (MRI artifact simulation)
        if random.random() < 0.25:  # 25% probability
            bias_transform = BiasField(
                data_key='image',
                clip_to_input_range=True
            )
            data_dict = bias_transform(data_dict)
        
        # Step 4: Restore label (unchanged by transforms)
        data_dict["label"] = original_label
        
        return data_dict
    
    def _apply_stage2_none_preset(self, data_dict: Dict, metadata: Dict) -> Dict:
        """
        Apply Stage 2 'none' preset: crop/pad to target size, no augmentation.
        
        For regression tasks, labels are not spatially transformed.
        """
        from yucca.modules.data.augmentation.transforms.cropping_and_padding import CropPad
        from task3_config import get_task3_config
        
        config = get_task3_config()
        patch_size = config["patch_size"]  # [256, 256, 32]
        
        # Step 1: Separate label from spatial transforms (regression task)
        original_label = data_dict["label"]
        data_dict["label"] = None  # Remove label from spatial processing
        
        # Step 2: Apply crop/pad to ensure consistent size (deterministic, no augmentation)
        croppad = CropPad(patch_size=patch_size)
        data_dict = croppad(data_dict, metadata)
        
        # Step 3: Restore label (unchanged)
        data_dict["label"] = original_label
        
        return data_dict

    def _apply_stage2_advanced_preset(self, data_dict: Dict, metadata: Dict) -> Dict:
        """
        Apply Stage 2 'advanced' preset: research-based aggressive augmentation.
        
        Based on state-of-the-art brain age regression papers with enhanced augmentation pipeline.
        More aggressive than basic but still conservative for brain age regression task.
        """
        from yucca.modules.data.augmentation.transforms.cropping_and_padding import CropPad
        from yucca.modules.data.augmentation.transforms import Spatial as SpatialTransform
        from yucca.modules.data.augmentation.transforms import Gamma, AdditiveNoise, BiasField, Blur, MultiplicativeNoise
        from task3_config import get_task3_config
        
        config = get_task3_config()
        patch_size = config["patch_size"]  # [256, 256, 32]
        
        # Step 1: Separate label from spatial transforms (regression task)
        original_label = data_dict["label"]
        data_dict["label"] = None  # Remove label from spatial processing
        
        # Step 2: Apply crop/pad to ensure consistent size (CRITICAL for DataLoader)
        croppad = CropPad(patch_size=patch_size)
        data_dict = croppad(data_dict, metadata)
        
        # Step 3: Apply advanced research-based augmentation pipeline
        # 3.1 Enhanced spatial augmentation
        spatial_transform = SpatialTransform(
            patch_size=patch_size,
            data_key='image',
            label_key='label',
            crop=False,
            cval='min',
            order=3,
            clip_to_input_range=True,
            random_crop=False,
            # More aggressive elastic deformation (still conservative for brain age)
            p_deform_per_sample=0.4,   # 40% probability
            deform_sigma=(8, 15),      # Wider range
            deform_alpha=(100, 400),   # Wider deformation range
            # Enhanced rotation parameters
            p_rot_per_sample=0.6,      # 60% probability
            p_rot_per_axis=0.7,        # 70% chance per axis
            x_rot_in_degrees=(-15.0, 15.0),  # Increased range
            y_rot_in_degrees=(-15.0, 15.0),  # Increased range
            z_rot_in_degrees=(-12.0, 12.0),  # Conservative for thick slices
            # Enhanced scaling
            p_scale_per_sample=0.5,    # 50% probability
            scale_factor=(0.85, 1.15), # Wider scaling range (from literature)
            skip_label=True
        )
        data_dict = spatial_transform(data_dict)
        
        # 3.2 Comprehensive intensity augmentation pipeline
        import random
        
        # Gamma correction (wider range for advanced preset)
        if random.random() < 0.6:  # 60% probability
            gamma_transform = Gamma(
                data_key='image',
                gamma_range=(0.8, 1.2),    # Wider range from literature
                p_invert_image=0.0,        # No inversion for brain age
                per_channel=True,
                clip_to_input_range=True
            )
            data_dict = gamma_transform(data_dict)
        
        # Enhanced additive noise
        if random.random() < 0.4:  # 40% probability
            noise_transform = AdditiveNoise(
                data_key='image',
                mean=(0.0, 0.0),           # Zero mean
                sigma=(0.02, 0.08),        # Slightly more noise
                clip_to_input_range=True
            )
            data_dict = noise_transform(data_dict)
        
        # Multiplicative noise (intensity variation)
        if random.random() < 0.3:  # 30% probability
            mult_noise_transform = MultiplicativeNoise(
                data_key='image',
                mean=(0.0, 0.0),           # Zero mean
                sigma=(0.01, 0.05),        # Conservative multiplier variation
                clip_to_input_range=True
            )
            data_dict = mult_noise_transform(data_dict)
        
        # Enhanced bias field simulation
        if random.random() < 0.4:  # 40% probability
            bias_transform = BiasField(
                data_key='image',
                clip_to_input_range=True
            )
            data_dict = bias_transform(data_dict)
        
        # Slight blur (simulate motion or acquisition artifacts)
        if random.random() < 0.2:  # 20% probability (conservative)
            blur_transform = Blur(
                data_key='image',
                sigma=(0.5, 1.0),          # Very slight blur
                p_per_channel=0.5,
                clip_to_input_range=True
            )
            data_dict = blur_transform(data_dict)
        
        # Step 4: Restore label (unchanged by spatial transforms)
        data_dict["label"] = original_label
        
        return data_dict

    def _apply_stage2_research_preset(self, data_dict: Dict, metadata: Dict) -> Dict:
        """
        Stage 2 'research' preset for brain age (T2/T1): LR mirror + small rigid affine + mild intensity jitter.
        """
        from yucca.modules.data.augmentation.transforms.cropping_and_padding import CropPad
        from yucca.modules.data.augmentation.transforms import Spatial as SpatialTransform
        from yucca.modules.data.augmentation.transforms import Gamma, AdditiveNoise, BiasField, Mirror
        from task3_config import get_task3_config
        import random

        config = get_task3_config()
        patch_size = config["patch_size"]  # e.g. [256, 256, 32]

        # 1) keep label out of spatial transforms
        original_label = data_dict.get("label", None)
        data_dict["label"] = None

        # 2) crop/pad to consistent size
        data_dict = CropPad(patch_size=patch_size)(data_dict, metadata)

        # 3a) LR mirror (axis 0 == x) — p=0.5 per sample; skip labels (regression)
        data_dict = Mirror(
            data_key="image",
            label_key="label",
            p_per_sample=1.0,
            axes=(0,), # only left–right
            p_mirror_per_axis=0.5,
            skip_label=True,
        )(data_dict)

        # 3b) small rigid affine (no elastic)
        data_dict = SpatialTransform(
            patch_size=patch_size,
            data_key="image",
            label_key="label",
            crop=False,
            cval="min",
            order=3,
            clip_to_input_range=True,
            random_crop=False,

            p_deform_per_sample=0.0,
            deform_sigma=None,
            deform_alpha=None,

            p_rot_per_sample=0.5,
            p_rot_per_axis=1.0,
            x_rot_in_degrees=(-5.0, 5.0),
            y_rot_in_degrees=(-5.0, 5.0),
            z_rot_in_degrees=(-3.0, 3.0),

            p_scale_per_sample=0.2,
            scale_factor=(0.98, 1.02),

            skip_label=True,
        )(data_dict)

        # 4) intensity jitter (mild, regression-safe)
        if random.random() < 0.5:
            data_dict = Gamma(
                data_key="image",
                gamma_range=(0.9, 1.1),
                p_invert_image=0.0,
                per_channel=True,
                clip_to_input_range=True
            )(data_dict)

        if random.random() < 0.3:
            data_dict = AdditiveNoise(
                data_key="image",
                mean=(0.0, 0.0),
                sigma=(0.01, 0.03),   # assumes inputs are z-normed/scaled to [0,1]
                clip_to_input_range=True
            )(data_dict)

        if random.random() < 0.3:
            data_dict = BiasField(
                data_key="image",
                clip_to_input_range=True
            )(data_dict)

        # 5) restore label
        data_dict["label"] = original_label
        return data_dict



def create_data_loader(
    data_root: str,
    batch_size: int = 2,
    num_workers: int = 4,
    split: str = "train",
    input_format: Optional[str] = None,
    shuffle: bool = True,
    drop_last: bool = False,
    config=None,
    subject_filter: Optional[List[str]] = None,
) -> DataLoader:
    """
    Create a DataLoader for Task 3 dataset.

    Args:
        data_root: Root directory containing data
        batch_size: Batch size
        num_workers: Number of worker processes
        split: Data split ("train", "val", "test")
        input_format: Input format ("auto", "npy", "nii.gz")
        shuffle: Whether to shuffle the data
        drop_last: Whether to drop the last incomplete batch
        config: Configuration dictionary (for MONAI preprocessing)
        subject_filter: List of subject IDs to include (for cross-validation folds)

    Returns:
        Configured DataLoader
    """
    if config is None:
        config = get_task3_config()

    # Check if MONAI preprocessing is enabled
    if config["use_monai_preprocessing"]:
        # Use MONAI preprocessing (MONAI is now required)
        logger.info("Using MONAI preprocessing pipeline")

        # For MONAI, we need to discover cases from .nii.gz files
        if input_format == "nii.gz" or input_format is None:
            # Discover cases from the data root
            # Try to infer labels directory from data root
            labels_root = None
            if data_root.endswith('preprocessed'):
                # If data root ends with 'preprocessed', try to find labels directory
                potential_labels_root = data_root.replace('preprocessed', 'labels')
                if os.path.exists(potential_labels_root):
                    labels_root = potential_labels_root
                    logger.info(f"📂 Found labels directory: {labels_root}")

            all_items = discover_cases_monai(
                root_preprocessed=data_root,
                root_labels=labels_root,
                allow_missing_modalities=config["use_single_modality"]
            )

            # Split into train/val if needed
            if split == "train":
                # For now, return all items as train (you might want to implement proper splitting)
                items = all_items
            elif split == "val":
                # For validation, you might want to use a subset
                items = all_items[:len(all_items)//5] if len(all_items) > 5 else all_items
            else:
                items = all_items

            # Get MONAI parameters from unified config with validation
            from config_validator import ConfigValidator
            
            config_validator = ConfigValidator(config, "preprocessing_config")
            monai_config = config_validator.validate_monai_config()
            target_spacing = monai_config["target_spacing"]
            patch_size = monai_config["patch_size"]
            
            # Log any configuration warnings
            config_validator.log_all_warnings()

            # Determine modalities based on configuration
            if config["use_single_modality"]:
                modalities = [config["single_modality"].lower()]
            else:
                modalities = ["t1", "t2"]

            # Create MONAI transforms
            if split == "train":
                transform = make_monai_train_transforms(
                    keys=modalities, target_spacing=target_spacing, patch_size=patch_size, config=config
                )
            else:
                transform = make_monai_val_transforms(
                    keys=modalities, target_spacing=target_spacing, patch_size=patch_size, config=config
                )

            # Create MONAI dataset with transforms
            dataset = MONAITask3Dataset(data_items=items, transform=transform, config=config)

        else:
            # Fallback to regular dataset for .npy files
            logger.warning("WARNING: MONAI preprocessing enabled but input format is not nii.gz, falling back to Yucca preprocessing")
            dataset = Task3Dataset(
                data_root=data_root,
                split=split,
                input_format=input_format,
                subject_filter=subject_filter,
            )
    else:
        # Use regular Yucca preprocessing
        logger.info("Using Yucca preprocessing pipeline")
        dataset = Task3Dataset(
            data_root=data_root,
            split=split,
            input_format=input_format,
            subject_filter=subject_filter,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=config.get("pin_memory", True),
        persistent_workers=config.get("persistent_workers", True) if num_workers > 0 else False,
        prefetch_factor=config.get("prefetch_factor", 4) if num_workers > 0 else None,
        drop_last=drop_last,
    )


# =============================================================================
# INFERENCE PREPROCESSING FUNCTIONS
# =============================================================================

def load_nifti_pair(
    t1_path: Union[str, Path],
    t2_path: Union[str, Path]
) -> Tuple[nib.Nifti1Image, nib.Nifti1Image]:
    """
    Load T1/T2 NIfTI file pair.

    Args:
        t1_path: Path to T1 NIfTI file
        t2_path: Path to T2 NIfTI file

    Returns:
        Tuple of (t1_img, t2_img) as nibabel images
    """
    t1_path = Path(t1_path)
    t2_path = Path(t2_path)

    logger.info(f"Loading NIfTI pair: {t1_path.name}, {t2_path.name}")

    # Validate paths exist
    if not t1_path.exists():
        raise FileNotFoundError(f"T1 file not found: {t1_path}")
    if not t2_path.exists():
        raise FileNotFoundError(f"T2 file not found: {t2_path}")
    
    # Load NIfTI files
    t1_img = nib.load(str(t1_path))
    t2_img = nib.load(str(t2_path))

    if t1_img.get_fdata().shape != t2_img.get_fdata().shape:
        logger.warning(f"T1 and T2 shapes don't match: T1{t1_img.shape} vs T2{t2_img.shape}")

    logger.info(f"Loaded NIfTI pair: T1{t1_img.shape}, T2{t2_img.shape}")
    return t1_img, t2_img


def preprocess_for_inference(
    volume: Union[np.ndarray, nib.Nifti1Image],
    target_size: Tuple[int, int, int] = (256, 256, 32),
) -> np.ndarray:
    """
    Preprocess single volume for inference using EXACT same Yucca pipeline as original fomo3_fusion.py.
    
    This ensures consistency between .npy (training) and .nii.gz (inference) inputs.
    """
    # Create nibabel image if needed
    if not hasattr(volume, 'get_fdata'):
        volume = nib.Nifti1Image(volume, np.eye(4))

    # Use EXACT same preprocessing as original fomo3_fusion.py
    images = [volume]
    main_config = get_task3_config()
    
    preprocessed_images, _ = preprocess_case_for_training_without_label(
        images=images,
        normalization_operation=["volume_wise_znorm"],
        allow_missing_modalities=False,  # CRITICAL: Match original exactly!
        crop_to_nonzero=main_config["crop_to_nonzero"],
        target_spacing=main_config.get("target_spacing", None),
        target_size=main_config.get("target_size", None)  # CRITICAL: Match original exactly!
    )

    # Normalize return type
    if isinstance(preprocessed_images, list):
        preprocessed_images = np.stack(preprocessed_images, axis=0)
    if isinstance(preprocessed_images, np.ndarray) and preprocessed_images.ndim == 3:
        preprocessed_images = preprocessed_images[None, ...]

    # Get result
    yucca_result = preprocessed_images[0]
    return yucca_result


def preprocess_pair_for_inference(
    t1_path: Union[str, Path],
    t2_path: Union[str, Path]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess T1/T2 pair for inference using EXACT same Yucca pipeline as original fomo3_fusion.py.

    Processes both modalities together to ensure spatial alignment and consistency.
    """
    # Load both NIfTI images
    t1_img = nib.load(str(t1_path))
    t2_img = nib.load(str(t2_path))

    # Use EXACT same preprocessing as original fomo3_fusion.py
    main_config = get_task3_config()
    
    preprocessed_images, _ = preprocess_case_for_training_without_label(
        images=[t1_img, t2_img],  # Process both together for spatial alignment
        normalization_operation=["volume_wise_znorm", "volume_wise_znorm"],
        allow_missing_modalities=False,  # CRITICAL: Match original exactly!
        crop_to_nonzero=main_config["crop_to_nonzero"],
        target_spacing=main_config.get("target_spacing", None),
        target_size=main_config.get("target_size", None)  # CRITICAL: Match original exactly!
    )

    # Extract individual modalities
    if isinstance(preprocessed_images, list):
        t1_data = preprocessed_images[0]
        t2_data = preprocessed_images[1]
    else:
        # If returned as array, extract first two modalities
        t1_data = preprocessed_images[0]
        t2_data = preprocessed_images[1]

    return t1_data, t2_data


def preprocess_for_inference_unified(
    t1_path: Union[str, Path],
    t2_path: Union[str, Path],
    single_modality: Optional[str] = None
) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Unified inference preprocessing that ALWAYS uses joint preprocessing for spatial consistency.
    
    This ensures perfect compatibility with NPY files generated by original fomo3_fusion.py.
    
    Args:
        t1_path: Path to T1 NIfTI file
        t2_path: Path to T2 NIfTI file
        single_modality: If specified ('T1' or 'T2'), returns only that modality
                        If None, returns both modalities
    
    Returns:
        If single_modality is None: Tuple[np.ndarray, np.ndarray] (T1, T2)
        If single_modality is specified: np.ndarray (selected modality only)
    
    Note:
        - ALWAYS performs joint preprocessing to maintain spatial alignment
        - Single modality selection happens AFTER preprocessing
        - This matches the original fomo3_fusion.py methodology
    """
    # Step 1: ALWAYS do joint preprocessing (like original fomo3_fusion.py)
    t1_data, t2_data = preprocess_pair_for_inference(t1_path, t2_path)
    
    # Step 2: Apply single modality selection if requested
    if single_modality is None:
        # Return both modalities
        return t1_data, t2_data
    elif single_modality.upper() == 'T1':
        # Return only T1
        return t1_data
    elif single_modality.upper() == 'T2':
        # Return only T2
        return t2_data
    else:
        raise ValueError(f"Invalid single_modality: {single_modality}. Must be 'T1', 'T2', or None")


def preprocess_for_inference_t2_only(
    t1_path: Union[str, Path],
    t2_path: Union[str, Path]
) -> np.ndarray:
    """
    Elegant helper for T2-only inference with guaranteed spatial consistency.
    
    Uses joint preprocessing then returns only T2 data.
    """
    return preprocess_for_inference_unified(t1_path, t2_path, single_modality='T2')


def preprocess_pair_for_inference_full_yucca_pipeline(
    t1_path: Union[str, Path],
    t2_path: Union[str, Path],
    split: str = "val",
    stage2_preset: str = "none"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply FULL Yucca 2-stage pipeline for inference (NIfTI → NPY → input) without writing NPY files.
    
    This function exactly replicates the training pipeline but for inference:
    - Stage 1: Yucca preprocessing (spatial + intensity normalization)
    - Stage 2: Yucca augmentation (crop/pad + optional augmentation)
    
    Args:
        t1_path: Path to T1 NIfTI file
        t2_path: Path to T2 NIfTI file  
        split: Data split ("val", "test") - determines augmentation behavior
        stage2_preset: Stage 2 preset ("none", "basic", "advanced", "research")
        
    Returns:
        Tuple of (t1_tensor, t2_tensor) as PyTorch tensors ready for model input
        
    Note:
        This gives EXACT same results as loading NPY files through the training pipeline.
    """
    # Stage 1: Apply Yucca Stage 1 preprocessing (equivalent to NPY generation)
    t1_data, t2_data = preprocess_pair_for_inference(t1_path, t2_path)
    
    # Stage 2: Apply Yucca Stage 2 augmentation pipeline (same as training)
    # Create data dict compatible with Yucca augmentation
    data_dict = {
        "file_path": str(t1_path),  # Use first modality path
        "image": np.stack([t1_data, t2_data], axis=0),  # Stack modalities [2, D, H, W]
        "label": np.array([0.0], dtype=np.float32),  # Dummy label for inference
    }
    
    # Apply Stage 2 transformations
    metadata = {"foreground_locations": []}
    
    # Get config for patch size and other parameters
    from task3_config import get_task3_config
    config = get_task3_config()
    
    # Import required Yucca transforms
    from yucca.modules.data.augmentation.transforms.cropping_and_padding import CropPad
    
    # Always apply crop/pad to target size (essential for model input)
    patch_size = config["patch_size"]  # [256, 256, 32]
    original_label = data_dict["label"]
    data_dict["label"] = None  # Remove label from spatial processing
    
    # Apply crop/pad
    croppad = CropPad(patch_size=patch_size)
    data_dict = croppad(data_dict, metadata)
    
    # Apply additional augmentation based on preset (usually "none" for inference)
    if stage2_preset == "basic" and split == "train":
        from yucca.modules.data.augmentation.transforms import Spatial as SpatialTransform
        from yucca.modules.data.augmentation.transforms import Gamma, AdditiveNoise, BiasField
        
        # Apply basic augmentation (same logic as _apply_stage2_basic_preset)
        spatial_transform = SpatialTransform(
            patch_size=patch_size,
            data_key='image',
            label_key='label',
            crop=False,
            cval='min',
            order=3,
            clip_to_input_range=True,
            random_crop=False,
            p_deform_per_sample=0.15,
            deform_sigma=(12, 18),
            deform_alpha=(150, 300),
            p_rot_per_sample=0.5,
            p_rot_per_axis=0.6,
            x_rot_in_degrees=(-12.0, 12.0),
            y_rot_in_degrees=(-12.0, 12.0),
            z_rot_in_degrees=(-8.0, 8.0),
            p_scale_per_sample=0.4,
            scale_factor=(0.88, 1.12),
            skip_label=True
        )
        data_dict = spatial_transform(data_dict)
        
        # Apply intensity augmentation with some probability
        import random
        if random.random() < 0.4:
            gamma_transform = Gamma(
                data_key='image',
                gamma_range=(0.88, 1.12),
                p_invert_image=0.0,
                per_channel=True,
                clip_to_input_range=True
            )
            data_dict = gamma_transform(data_dict)
    
    # For inference, typically use "none" preset (deterministic, no augmentation)
    # The crop/pad step above is always applied regardless of preset
    
    # Restore label
    data_dict["label"] = original_label
    
    # Convert to torch tensors
    import torch
    data_dict["image"] = torch.from_numpy(data_dict["image"]).float()
    
    # Extract modalities
    if data_dict["image"].ndim == 4 and data_dict["image"].shape[0] >= 2:
        t1_tensor = data_dict["image"][0:1]  # [1, D, H, W]
        t2_tensor = data_dict["image"][1:2]  # [1, D, H, W]
    else:
        raise ValueError(f"Unexpected image shape: {data_dict['image'].shape}. Expected 4D tensor with at least 2 modalities.")
    
    return t1_tensor, t2_tensor




def _apply_full_preprocessing(volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
    """Apply full preprocessing pipeline."""
    volume = volume.astype(np.float32)

    # Stage-1 preprocessing
    volume = _crop_to_nonzero(volume)
    volume = _volume_wise_znorm(volume)

    # Stage-2 preprocessing
    volume = _resize_volume_inference(volume, target_size)

    return volume


def _crop_to_nonzero(volume: np.ndarray) -> np.ndarray:
    """Crop volume to nonzero regions."""
    nonzero_mask = volume != 0

    if not np.any(nonzero_mask):
        return volume

    nonzero_coords = np.argwhere(nonzero_mask)
    min_coords = nonzero_coords.min(axis=0)
    max_coords = nonzero_coords.max(axis=0)

    padding = 2
    min_coords = np.maximum(min_coords - padding, 0)
    max_coords = np.minimum(max_coords + padding + 1, np.array(volume.shape))

    cropped = volume[
        min_coords[0]:max_coords[0],
        min_coords[1]:max_coords[1],
        min_coords[2]:max_coords[2]
    ]

    return cropped


def _volume_wise_znorm(volume: np.ndarray) -> np.ndarray:
    """Apply volume-wise z-score normalization."""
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
    """Resize volume for inference with cropping/padding."""
    current_size = np.array(volume.shape, dtype=int)
    target_size = np.array(target_size, dtype=int)

    if np.array_equal(current_size, target_size):
        return volume

    # For each axis, crop or pad symmetrically
    pad_width = []
    crop_slices = []

    for i in range(3):
        cur = current_size[i]
        tgt = target_size[i]
        if cur == tgt:
            pad_width.append((0, 0))
            crop_slices.append(slice(None))
        elif cur > tgt:
            # Crop centrally
            crop_before = (cur - tgt) // 2
            crop_after = crop_before + tgt
            pad_width.append((0, 0))
            crop_slices.append(slice(crop_before, crop_after))
        else:
            # Need to pad symmetrically
            pad_total = tgt - cur
            pad_before = pad_total // 2
            pad_after = pad_total - pad_before
            pad_width.append((pad_before, pad_after))
            crop_slices.append(slice(None))

    # Apply cropping first
    if any(c.start is not None or c.stop is not None for c in crop_slices):
        volume = volume[tuple(crop_slices)]

    # Apply padding if needed
    if any(p != (0, 0) for p in pad_width):
        volume = np.pad(volume, pad_width, mode='constant', constant_values=0)

    return volume


def _manual_crop_pad_to_target(volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
    """Manually crop/pad volume to target size (fallback for Yucca issues)."""
    current_size = np.array(volume.shape, dtype=int)
    target_size = np.array(target_size, dtype=int)

    if np.array_equal(current_size, target_size):
        return volume

    # For each axis, crop or pad symmetrically
    pad_width = []
    crop_slices = []

    for i in range(3):
        cur = current_size[i]
        tgt = target_size[i]
        if cur == tgt:
            pad_width.append((0, 0))
            crop_slices.append(slice(None))
        elif cur > tgt:
            # Crop centrally
            crop_before = (cur - tgt) // 2
            crop_after = crop_before + tgt
            pad_width.append((0, 0))
            crop_slices.append(slice(crop_before, crop_after))
        else:
            # Need to pad symmetrically
            pad_total = tgt - cur
            pad_before = pad_total // 2
            pad_after = pad_total - pad_before
            pad_width.append((pad_before, pad_after))
            crop_slices.append(slice(None))

    # Apply cropping first
    if any(c.start is not None or c.stop is not None for c in crop_slices):
        volume = volume[tuple(crop_slices)]

    # Apply padding if needed
    if any(p != (0, 0) for p in pad_width):
        volume = np.pad(volume, pad_width, mode='constant', constant_values=0)

    return volume


def discover_subjects(data_dir: Union[str, Path]) -> List[Dict[str, str]]:
    """
    Discover subjects in data directory.

    Args:
        data_dir: Directory containing subject subdirectories

    Returns:
        List of dictionaries with subject information
    """
    data_dir = Path(data_dir)
    subjects = []

    # Look for subject directories
    for item in sorted(data_dir.iterdir()):
        if not item.is_dir():
            continue

        subject_id = item.name

        # Check for NPY format
        t1_npy = item / "T1.npy"
        t2_npy = item / "T2.npy"
        label_file = item / "label.txt"

        if t1_npy.exists() and t2_npy.exists() and label_file.exists():
            subjects.append({
                "subject_id": subject_id,
                "t1_path": str(t1_npy),
                "t2_path": str(t2_npy),
                "label_path": str(label_file),
                "format": "npy"
            })
            continue

        # Check for NIfTI format
        session_dirs = [d for d in item.iterdir() if d.is_dir() and d.name.startswith("ses_")]
        for session_dir in session_dirs:
            t1_nii = session_dir / "t1.nii.gz"
            t2_nii = session_dir / "t2.nii.gz"

            if t1_nii.exists() and t2_nii.exists():
                label_file = item / "label.txt"
                if not label_file.exists():
                    label_file = session_dir / "label.txt"

                if label_file.exists():
                    subjects.append({
                        "subject_id": subject_id,
                        "session_id": session_dir.name,
                        "t1_path": str(t1_nii),
                        "t2_path": str(t2_nii),
                        "label_path": str(label_file),
                        "format": "nii.gz"
                    })
                    break

    logger.info(f"Discovered {len(subjects)} subjects")
    return subjects


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def normalize_age(age: float, age_mean: float = 61.87, age_std: float = 15.09) -> float:
    """Normalize age for training."""
    return (age - age_mean) / age_std


def denormalize_age(normalized_age: float, age_mean: float = 61.87, age_std: float = 15.09) -> float:
    """Denormalize age for inference."""
    return normalized_age * age_std + age_mean


def compute_batch_statistics(batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Compute statistics for a batch of data."""
    t1_data = batch['t1'].numpy()
    t2_data = batch['t2'].numpy()
    labels = batch['label'].numpy()

    return {
        't1_mean': float(np.mean(t1_data)),
        't1_std': float(np.std(t1_data)),
        't1_min': float(np.min(t1_data)),
        't1_max': float(np.max(t1_data)),
        't2_mean': float(np.mean(t2_data)),
        't2_std': float(np.std(t2_data)),
        't2_min': float(np.min(t2_data)),
        't2_max': float(np.max(t2_data)),
        'age_mean': float(np.mean(labels)),
        'age_std': float(np.std(labels)),
        'age_min': float(np.min(labels)),
        'age_max': float(np.max(labels)),
    }


# =============================================================================
# MONAI PREPROCESSING SUPPORT
# =============================================================================

class MONAITask3Dataset(Dataset):
    """
    MONAI-based dataset for Task 3 with single modality support.
    """

    def __init__(self, data_items: List[Dict], transform=None, config=None):
        self.data_items = data_items
        self.transform = transform
        self.config = config or get_task3_config()

        # Single modality configuration
        self.use_single_modality = self.config["use_single_modality"]
        self.single_modality = self.config["single_modality"]

        # Determine which modalities to use
        if self.use_single_modality:
            self.modalities = [self.single_modality.lower()]
        else:
            self.modalities = ["t1", "t2"]

        # Age normalization
        self.age_mean = self.config["age_mean"]
        self.age_std = self.config["age_std"]

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample using MONAI transforms."""
        item = self.data_items[idx]

        # Apply MONAI transform if available
        if self.transform is not None:
            transformed = self.transform(item)
        else:
            transformed = item

        # Extract image and prepare for model
        image = transformed["image"]  # [C, D, H, W] where C = num_modalities

        # Handle single vs dual modality
        if self.use_single_modality:
            if self.single_modality == "T2":
                # For single T2, we expect image shape [1, D, H, W]
                t1_tensor = torch.zeros_like(image)  # Dummy
                t2_tensor = image
            elif self.single_modality == "T1":
                # For single T1, we expect image shape [1, D, H, W]
                t1_tensor = image
                t2_tensor = torch.zeros_like(image)  # Dummy
        else:
            # Dual modality: split the concatenated image
            if image.shape[0] >= 2:
                t1_tensor = image[0:1]  # [1, D, H, W]
                t2_tensor = image[1:2]  # [1, D, H, W]
            else:
                # Fallback: duplicate single modality
                t1_tensor = image
                t2_tensor = image

        # Age label (already normalized if present in transform)
        if "age" in transformed:
            age_normalized = transformed["age"]
            if isinstance(age_normalized, torch.Tensor):
                age_normalized = age_normalized.item()
            # Apply age normalization if not already done
            if not hasattr(self, '_age_already_normalized'):
                age_normalized = (age_normalized - self.age_mean) / self.age_std
        else:
            age_normalized = 0.0  # Default/fallback

        label_tensor = torch.tensor([age_normalized], dtype=torch.float32)

        return {
            "t1": t1_tensor,
            "t2": t2_tensor,
            "label": label_tensor,
            "subject_id": item.get("case_id", f"subject_{idx}"),
            "format": "monai_nii.gz"
        }


def _read_age_from_label(label_file: Path) -> Optional[float]:
    """Parse age from label.txt file (raw age, no normalization)."""
    if not label_file.exists() or label_file.stat().st_size == 0:
        return None

    txt = label_file.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:  # Empty file
        return None

    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", txt)
    return float(m.group(0)) if m else None


def discover_cases_monai(
    root_preprocessed: str | Path,
    modalities: List[str] = None,
    session_glob: str = "ses_*",
    label_filename: str = "label.txt",
    allow_missing_label: bool = False,
    allow_missing_modalities: bool = False,
    root_labels: str | Path | None = None,
) -> List[Dict]:
    """
    Auto-discover cases for MONAI preprocessing.
    Supports single modality (T2) and dual modality (T1+T2).

    Args:
        root_preprocessed: Directory containing preprocessed images
        modalities: List of modalities to look for (e.g., ["t1", "t2"])
        session_glob: Glob pattern for session directories
        label_filename: Name of the label file
        allow_missing_label: Whether to allow missing labels
        allow_missing_modalities: Whether to allow missing modalities
        root_labels: Directory containing labels (if None, uses root_preprocessed)
    """
    if modalities is None:
        modalities = ["t1", "t2"]

    root = Path(root_preprocessed)
    if not root.exists():
        raise FileNotFoundError(f"root_preprocessed not found: {root}")

    # Determine labels root (separate or same as preprocessed)
    labels_root = Path(root_labels) if root_labels is not None else root

    items: List[Dict] = []

    for sub_dir in sorted(root.glob("sub_*")):
        if not sub_dir.is_dir():
            continue

        # Read age label from labels directory
        age = None
        labels_sub_dir = labels_root / sub_dir.name
        if labels_sub_dir.exists():
            label_file = labels_sub_dir / label_filename
            if label_file.exists():
                age = _read_age_from_label(label_file)
            if age is None and not allow_missing_label:
                # Try to find in session subdirectories as fallback
                for ses_dir in sorted(labels_sub_dir.glob(f"{session_glob}")):
                    lf = ses_dir / label_filename
                    if lf.exists():
                        age = _read_age_from_label(lf)
                        if age is not None:
                            break

        if age is None and not allow_missing_label:
            continue

        # Enumerate sessions
        session_dirs = [p for p in sorted(sub_dir.glob(f"{session_glob}")) if p.is_dir()]
        if not session_dirs:
            session_dirs = [sub_dir]  # Fallback: images directly under sub_XX

        for ses_dir in session_dirs:
            record: Dict[str, str] = {
                "case_id": sub_dir.name,
                "session": ses_dir.name
            }

            ok_modalities = True
            for m in modalities:
                # Look for .nii.gz or .nii files
                cand_gz = ses_dir / f"{m}.nii.gz"
                cand_nii = ses_dir / f"{m}.nii"
                if cand_gz.exists():
                    record[m] = str(cand_gz)
                elif cand_nii.exists():
                    record[m] = str(cand_nii)
                else:
                    ok_modalities = False
                    if not allow_missing_modalities:
                        break

            if not ok_modalities and not allow_missing_modalities:
                continue

            if age is not None:
                record["age"] = float(age)

            items.append(record)

    if len(items) == 0:
        raise RuntimeError(f"No valid cases found under: {root}")

    return items


def _concat_modalities_monai(name_out: str = "image", keys=None):
    """Stack multiple modalities along channel dimension."""
    if keys is None:
        keys = ["t1", "t2"]
    return ConcatItemsd(keys=list(keys), name=name_out, dim=0)


def make_monai_val_transforms(
    keys: List[str] = None,
    target_spacing: Tuple[float, float, float] = None,
    patch_size: Tuple[int, int, int] = None,
    config=None,
):
    """Create MONAI validation transforms."""
    if config is None:
        config = get_task3_config()

    if keys is None:
        keys = ["t1", "t2"] if not config["use_single_modality"] else [config["single_modality"].lower()]

    if target_spacing is None:
        target_spacing = tuple(config.get("target_spacing", [0.5078, 0.7917, 6.0000]))

    if patch_size is None:
        patch_size = tuple(config.get("patch_size", [256, 256, 32]))

    img_keys = list(keys)
    tf = [
        LoadImaged(keys=img_keys),
        EnsureChannelFirstd(keys=img_keys),
        Orientationd(keys=img_keys, axcodes="RAS"),
        Spacingd(keys=img_keys, pixdim=target_spacing, mode=("bilinear",) * len(img_keys)),
        NormalizeIntensityd(keys=img_keys, nonzero=True, channel_wise=True),
        ResizeWithPadOrCropd(keys=img_keys, spatial_size=patch_size),
        _concat_modalities_monai(name_out="image", keys=img_keys),
        EnsureTyped(keys=["image", "age"] if "age" in img_keys else ["image"]),
    ]
    return Compose(tf)


def make_monai_train_transforms(
    keys: List[str] = None,
    target_spacing: Tuple[float, float, float] = None,
    patch_size: Tuple[int, int, int] = None,
    config=None,
):
    """Create MONAI training transforms with augmentations."""
    if config is None:
        config = get_task3_config()

    if keys is None:
        keys = ["t1", "t2"] if not config["use_single_modality"] else [config["single_modality"].lower()]

    if target_spacing is None:
        target_spacing = tuple(config.get("target_spacing", [0.5078, 0.7917, 6.0000]))

    if patch_size is None:
        patch_size = tuple(config.get("patch_size", [256, 256, 32]))

    img_keys = list(keys)
    tf = [
        LoadImaged(keys=img_keys),
        EnsureChannelFirstd(keys=img_keys),
        Orientationd(keys=img_keys, axcodes="RAS"),
        Spacingd(keys=img_keys, pixdim=target_spacing, mode=("bilinear",) * len(img_keys)),
        NormalizeIntensityd(keys=img_keys, nonzero=True, channel_wise=True),

        # Spatial augmentations (synchronized across modalities)
        RandAffined(
            keys=img_keys, prob=0.5,
            rotate_range=(0.087, 0.087, 0.087),  # ~5 degrees
            translate_range=(3, 3, 3),           # voxels
            scale_range=(0.05, 0.05, 0.05),
            mode=("bilinear",) * len(img_keys),
        ),
        RandFlipd(keys=img_keys, prob=0.5, spatial_axis=0),  # LR flip

        # Intensity augmentations
        RandBiasFieldd(keys=img_keys, prob=0.3, coeff_range=(0.0, 0.3)),
        RandGaussianNoised(keys=img_keys, prob=0.3, mean=0.0, std=0.01),
        RandGaussianSmoothd(keys=img_keys, prob=0.2,
                           sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),

        # Size harmonization
        ResizeWithPadOrCropd(keys=img_keys, spatial_size=patch_size),

        # Concatenate modalities
        _concat_modalities_monai(name_out="image", keys=img_keys),
        EnsureTyped(keys=["image", "age"]),
    ]
    return Compose(tf)


def create_monai_loaders(
    train_items: List[Dict],
    val_items: List[Dict],
    batch_size: int = 4,
    num_workers: int = 4,
    config=None,
):
    """Create MONAI-based data loaders."""
    if config is None:
        config = get_task3_config()

    # Determine modalities based on configuration
    if config["use_single_modality"]:
        modalities = [config["single_modality"].lower()]
    else:
        modalities = ["t1", "t2"]

    # Get MONAI parameters from unified config
    target_spacing = tuple(config.get("target_spacing", [0.5078, 0.7917, 6.0000]))
    patch_size = tuple(config.get("patch_size", [256, 256, 32]))

    # Create transforms
    train_transform = make_monai_train_transforms(
        keys=modalities, target_spacing=target_spacing, patch_size=patch_size, config=config
    )
    val_transform = make_monai_val_transforms(
        keys=modalities, target_spacing=target_spacing, patch_size=patch_size, config=config
    )

    # Create datasets
    train_ds = MONAITask3Dataset(data_items=train_items, transform=train_transform, config=config)
    val_ds = MONAITask3Dataset(data_items=val_items, transform=val_transform, config=config)

    # Create data loaders
    train_loader = MONAIDataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = MONAIDataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader


# =============================================================================
# USAGE EXAMPLES AND TESTING
# =============================================================================

def test_preprocessing_toggle():
    """
    Test function to demonstrate MONAI vs Yucca preprocessing toggle.

    Usage:
    1. Set use_monai_preprocessing: True/False in task3_config.py
    2. Run this function to see which preprocessing pipeline is used

    For MONAI preprocessing:
    - Set use_monai_preprocessing: True
    - Install MONAI: pip install monai[all] nibabel
    - Data should be in .nii.gz format

    For Yucca preprocessing:
    - Set use_monai_preprocessing: False (default)
    - Data can be .npy (processed) or .nii.gz (will be processed)
    """
    config = get_task3_config()

    print("🔧 PREPROCESSING CONFIGURATION TEST")
    print("=" * 50)
    print(f"Single modality: {config['use_single_modality']}")
    if config["use_single_modality"]:
        print(f"Single modality type: {config['single_modality']}")
    print(f"MONAI preprocessing: {config['use_monai_preprocessing']}")
    print()

    if config["use_monai_preprocessing"]:
        print("Using MONAI preprocessing pipeline (required)")
        print("Features:")
        print("  • LoadImaged, EnsureChannelFirstd, Orientationd")
        print("  • Advanced augmentations (RandAffine, RandBiasField, etc.)")
        print("  • Built-in data discovery and transforms")
        print("  • Optimized for .nii.gz files")

        # Test data discovery
        test_preprocessed = "/data/weidong/fomo_finetune/fomo-task3/preprocessed"
        test_labels = "/data/weidong/fomo_finetune/fomo-task3/labels"
        if os.path.exists(test_preprocessed):
            items = discover_cases_monai(
                root_preprocessed=test_preprocessed,
                root_labels=test_labels
            )
            print(f"  • Discovered {len(items)} cases from {test_preprocessed}")
        else:
            print(f"  • Test data path not found: {test_preprocessed}")

    else:
        print("Using Yucca preprocessing pipeline")
        print("Features:")
        print("  • preprocess_case_for_training_without_label")
        print("  • Volume-wise Z-score normalization")
        print("  • Crop to nonzero regions")
        print("  • Compatible with .npy and .nii.gz files")
        print("  • Optimized for medical imaging preprocessing")

    print("\n📋 RECOMMENDED USAGE:")
    print("=" * 50)
    print("For research flexibility & debugging:")
    print("  → Use Yucca preprocessing (default)")
    print()
    print("For production & advanced augmentations:")
    print("  → Use MONAI preprocessing")
    print("  → Requires: pip install monai[all] nibabel")
    print()
    print("For single modality experiments:")
    print("  → Set use_single_modality: True")
    print("  → Set single_modality: 'T2' or 'T1'")


# =============================================================================
# DATA PIPELINE FACTORY FUNCTIONS
# =============================================================================

def create_data_loader_with_pipeline(
    data_root: str,
    pipeline: str = "yucca",
    split: str = "train",
    batch_size: int = 2,
    num_workers: int = 4,
    shuffle: Optional[bool] = None,
    config: Optional[Dict[str, Any]] = None,
    subject_filter: Optional[List[str]] = None,
    **kwargs
) -> DataLoader:
    """
    Create data loader using specified pipeline (Yucca or MONAI).
    
    Args:
        data_root: Path to data directory
        pipeline: "yucca" or "monai"
        split: "train", "val", or "test"
        batch_size: Batch size
        num_workers: Number of worker processes
        shuffle: Whether to shuffle data (auto-determined if None)
        config: Configuration dictionary
        subject_filter: List of subject IDs to include
        **kwargs: Additional arguments
        
    Returns:
        DataLoader for the specified pipeline
    """
    if config is None:
        config = get_task3_config()
    
    # Update config with pipeline selection
    config = config.copy()
    config["data_pipeline"] = pipeline
    
    if pipeline == "yucca":
        # Use existing Yucca-based data loader
        return create_data_loader(
            data_root=data_root,
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            config=config,
            subject_filter=subject_filter,
            **kwargs
        )
    
    elif pipeline == "monai":
        # Check if MONAI is available
        try:
            from monai_preproc import (
                discover_cases, split_train_val, make_loaders,
                make_infer_loader, BatchAug
            )
        except ImportError:
            raise ImportError("MONAI pipeline requested but not available. Install with: pip install monai[all]")
        
        # Use MONAI-based data loader
        return create_monai_data_loader(
            data_root=data_root,
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            config=config,
            subject_filter=subject_filter,
            **kwargs
        )
    
    else:
        raise ValueError(f"Unknown pipeline: {pipeline}. Must be 'yucca' or 'monai'")


def create_monai_data_loader(
    data_root: str,
    split: str = "train",
    batch_size: int = 2,
    num_workers: int = 4,
    shuffle: Optional[bool] = None,
    config: Optional[Dict[str, Any]] = None,
    subject_filter: Optional[List[str]] = None,
    **kwargs
) -> DataLoader:
    """
    Create MONAI-based data loader.
    
    Args:
        data_root: Path to data directory
        split: "train", "val", or "test"
        batch_size: Batch size
        num_workers: Number of worker processes
        shuffle: Whether to shuffle data
        config: Configuration dictionary
        subject_filter: List of subject IDs to include
        **kwargs: Additional arguments
        
    Returns:
        MONAI-based DataLoader
    """
    from monai_preproc import discover_cases, split_train_val, make_loaders
    
    if config is None:
        config = get_task3_config()
    
    # Auto-determine shuffle if not specified
    if shuffle is None:
        shuffle = (split == "train")
    
    logger.info(f"Creating MONAI data loader for {split} split")
    
    # Discover cases using MONAI format
    # Auto-detect labels directory as sibling to preprocessed data
    data_path = Path(data_root)
    
    # For MONAI pipeline, data_root should point to parent containing preprocessed/ and labels/
    # Check if data_root already contains preprocessed/ and labels/ subdirectories
    if (data_path / "preprocessed").exists() and (data_path / "labels").exists():
        preprocessed_path = data_path / "preprocessed"
        labels_path = data_path / "labels"
    else:
        # Assume data_root is already the preprocessed directory
        preprocessed_path = data_path
        labels_path = data_path.parent / "labels"
        if not labels_path.exists():
            labels_path = None
    
    all_cases = discover_cases(
        root_preprocessed=preprocessed_path,
        modalities=("t1", "t2"),
        allow_missing_label=False,
        root_labels=labels_path
    )
    
    # Filter by subject_filter if provided
    if subject_filter:
        # Convert Yucca format subject IDs (FOMO3_sub_X) to MONAI format (sub_X)
        monai_subject_filter = []
        for subject_id in subject_filter:
            if subject_id.startswith("FOMO3_sub_"):
                # Convert FOMO3_sub_X to sub_X
                monai_id = subject_id.replace("FOMO3_", "")
                monai_subject_filter.append(monai_id)
            else:
                # Keep as is for direct MONAI format
                monai_subject_filter.append(subject_id)
        
        filtered_cases = []
        for case in all_cases:
            if case["case_id"] in monai_subject_filter and "age" in case:
                filtered_cases.append(case)
        all_cases = filtered_cases
        logger.info(f"Filtered to {len(all_cases)} subjects based on subject_filter (with ages)")
        logger.info(f"Subject filter conversion: {len(subject_filter)} Yucca IDs -> {len(monai_subject_filter)} MONAI IDs")
    else:
        # Ensure all cases have age even when no filtering
        all_cases = [case for case in all_cases if "age" in case]
        logger.info(f"Using {len(all_cases)} subjects (all with ages)")
    
    if not all_cases:
        raise ValueError(f"No cases found in {data_root}")
    
    # When subject_filter is provided (k-fold training), skip internal train/val split
    # because the k-fold split already provides train/val assignments
    if subject_filter:
        # Use all filtered cases directly for the requested split
        cases = all_cases
        logger.info(f"Using k-fold split: {len(cases)} subjects for {split} split")
    else:
        # Only do internal train/val split when no subject filtering (full dataset training)
        train_cases, val_cases = split_train_val(
            all_cases, 
            val_ratio=0.2, 
            seed=config["random_seed"]
        )
        
        # Select cases based on split
        if split == "train":
            cases = train_cases
        elif split in ["val", "validation"]:
            cases = val_cases
        elif split == "test":
            # For test split, use all cases (no labels needed)
            cases = all_cases
        else:
            raise ValueError(f"Unknown split: {split}")
        
        logger.info(f"Using internal split: {len(cases)} subjects for {split} split")
    
    # Get MONAI configuration
    target_spacing = config.get("target_spacing", [0.5078, 0.7917, 6.0000])
    patch_size = config.get("patch_size", [256, 256, 32])
    
    # Create MONAI data loaders
    if split == "train":
        # For k-fold, create dummy val set; for regular split, use actual val_cases
        dummy_val = cases[:1] if subject_filter else val_cases[:1]
        train_loader, _ = make_loaders(
            train_items=cases,
            val_items=dummy_val,  # Minimal dummy val set for MONAI
            batch_size=batch_size,
            num_workers=num_workers,
            target_spacing=target_spacing,
            patch_size=patch_size,
            img_keys=("t1", "t2"),
            label_key="label"
        )
        return train_loader
    else:
        # For k-fold, create dummy train set; for regular split, use actual train_cases
        dummy_train = cases[:1] if subject_filter else train_cases[:1]
        _, val_loader = make_loaders(
            train_items=dummy_train,  # Minimal dummy train set for MONAI
            val_items=cases,
            batch_size=batch_size,
            num_workers=num_workers,
            target_spacing=target_spacing,
            patch_size=patch_size,
            img_keys=("t1", "t2"),
            label_key="label"
        )
        return val_loader


def get_pipeline_info(pipeline: str) -> Dict[str, Any]:
    """
    Get information about a data pipeline.
    
    Args:
        pipeline: Pipeline name ("yucca" or "monai")
        
    Returns:
        Dictionary with pipeline information
    """
    if pipeline == "yucca":
        return {
            "name": "Yucca",
            "description": "Standard Yucca preprocessing pipeline",
            "available": True,
            "features": [
                "Volume-wise Z-normalization",
                "Crop to non-zero",
                "Resize to target size",
                "Optimized for .npy format"
            ],
            "target_size": [256, 256, 32],
            "target_spacing": [0.5078, 0.7917, 6.0000]
        }
    
    elif pipeline == "monai":
        monai_available = False
        try:
            import monai_preproc
            monai_available = True
        except ImportError:
            pass
            
        return {
            "name": "MONAI",
            "description": "Advanced MONAI preprocessing with augmentations",
            "available": monai_available,
            "features": [
                "Advanced augmentations",
                "MixUp and CutMix support",
                "Flexible transforms",
                "Optimized for .nii.gz format"
            ] if monai_available else ["Not available - install MONAI"],
            "target_size": [128, 128, 128],
            "target_spacing": [1.0, 1.0, 1.0]
        }
    
    else:
        return {
            "name": "Unknown",
            "description": f"Unknown pipeline: {pipeline}",
            "available": False,
            "features": [],
            "error": f"Unknown pipeline: {pipeline}"
        }


def list_available_pipelines() -> Dict[str, Dict[str, Any]]:
    """
    List all available data pipelines.
    
    Returns:
        Dictionary mapping pipeline names to their information
    """
    pipelines = {}
    for pipeline in ["yucca", "monai"]:
        pipelines[pipeline] = get_pipeline_info(pipeline)
    
    return pipelines


def switch_data_pipeline(new_pipeline: str, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Switch the active data pipeline.
    
    Args:
        new_pipeline: Pipeline to switch to ("yucca" or "monai")
        config: Configuration to update (creates new if None)
        
    Returns:
        Updated configuration
    """
    if config is None:
        config = get_task3_config()
    
    # Validate pipeline
    pipeline_info = get_pipeline_info(new_pipeline)
    if not pipeline_info["available"]:
        raise ValueError(f"Pipeline '{new_pipeline}' is not available: {pipeline_info.get('error', 'Unknown error')}")
    
    # Update configuration
    updated_config = config.copy()
    updated_config["data_pipeline"] = new_pipeline
    
    # Update pipeline-specific settings
    if new_pipeline == "monai":
        updated_config["use_monai_preprocessing"] = True
        updated_config["patch_size"] = pipeline_info["target_size"]
        updated_config["target_spacing"] = pipeline_info["target_spacing"]
    else:
        updated_config["use_monai_preprocessing"] = False
        updated_config["patch_size"] = pipeline_info["target_size"]
        updated_config["target_spacing"] = pipeline_info["target_spacing"]
    
    logger.info(f"Switched data pipeline to: {new_pipeline}")
    logger.info(f"   Target size: {pipeline_info['target_size']}")
    logger.info(f"   Target spacing: {pipeline_info['target_spacing']}")
    
    return updated_config




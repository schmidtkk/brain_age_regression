"""
Task 3 Dataset - Dual-Modality T1/T2 Support

This module implements a dataset for Task 3 (Brain Age Regression) that supports
both .npy (training) and .nii.gz (inference) input formats with validation.

Key Features:
- Dual-modality T1/T2 support
- Flexible input format handling
- Age regression labels
- Preprocessing validation
- CUDA-compatible data loading
"""

import os
import json
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path

# Import configuration
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from config import get_task3_config


class Task3Dataset(Dataset):
    """
    Task 3 Dataset for dual-modality T1/T2 brain age regression.
    
    Supports both .npy (training) and .nii.gz (inference) input formats
    with automatic detection and validation.
    """
    
    def __init__(
        self,
        data_root: str,
        patch_size: Tuple[int, int, int],
        split: str = "train",
        allow_missing_modalities: bool = False,
        transform: Optional[callable] = None,
        target_transform: Optional[callable] = None,
        input_format: Optional[str] = None,  # "auto", "npy", "nii.gz"
    ):
        """
        Initialize Task 3 dataset.
        
        Args:
            data_root: Root directory containing data
            patch_size: Target patch size (D, H, W)
            split: Data split ("train", "val", "test")
            allow_missing_modalities: Whether to allow missing T1 or T2
            transform: Optional data augmentation transforms
            target_transform: Optional target transforms
            input_format: Force specific input format ("auto" for detection)
        """
        super().__init__()
        
        # Load configuration
        self.config = get_task3_config()
        
        # Validate configuration
        self._validate_config()
        
        # Store parameters
        self.data_root = Path(data_root)
        self.patch_size = patch_size
        self.split = split
        self.allow_missing_modalities = allow_missing_modalities
        self.transform = transform
        self.target_transform = target_transform
        self.input_format = input_format or "auto"
        
        # Validate patch size matches configuration
        if list(patch_size) != self.config["patch_size"]:
            print(f"⚠️  Warning: Dataset patch size {patch_size} != config {self.config['patch_size']}")
        
        # Initialize data
        self.samples = []
        self.modality_mapping = {}
        self._load_data()
        
        print(f"✅ Task3Dataset initialized: {len(self.samples)} samples, split: {split}")
        print(f"   Data root: {data_root}")
        print(f"   Patch size: {patch_size}")
        print(f"   Input format: {self.input_format}")
    
    def _validate_config(self):
        """Validate that the configuration is correct for Task 3."""
        if self.config["modalities"] != ("T1", "T2"):
            raise ValueError("Task 3 must have exactly T1 and T2 modalities")
        
        if self.config["task_type"] != "regression":
            raise ValueError("Task 3 must be regression task")
    
    def _load_data(self):
        """Load and validate data samples."""
        if not self.data_root.exists():
            raise FileNotFoundError(f"Data root directory not found: {self.data_root}")
        
        # Detect input format if auto
        if self.input_format == "auto":
            self.input_format = self._detect_input_format()
            print(f"🔍 Auto-detected input format: {self.input_format}")
        
        # Load samples based on detected format
        if self.input_format == "npy":
            self._load_npy_samples()
        elif self.input_format == "nii.gz":
            self._load_nii_samples()
        else:
            raise ValueError(f"Unsupported input format: {self.input_format}")
        
        # Validate samples
        self._validate_samples()
    
    def _detect_input_format(self) -> str:
        """
        Automatically detect the input format by examining the data directory.
        
        Returns:
            Detected format: "npy" or "nii.gz"
        """
        # Check for .npy files first (training format)
        npy_files = list(self.data_root.rglob("*.npy"))
        if npy_files:
            print(f"🔍 Found {len(npy_files)} .npy files")
            return "npy"
        
        # Check for .nii.gz files (inference format)
        nii_files = list(self.data_root.rglob("*.nii.gz"))
        if nii_files:
            print(f"🔍 Found {len(nii_files)} .nii.gz files")
            return "nii.gz"
        
        raise FileNotFoundError(f"No .npy or .nii.gz files found in {self.data_root}")
    
    def _load_npy_samples(self):
        """Load samples from .npy format (training data)."""
        # Look for subject directories with T1.npy and T2.npy files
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
        
        print(f"📁 Loaded {len(self.samples)} .npy samples")
    
    def _load_nii_samples(self):
        """Load samples from .nii.gz format (inference data)."""
        # Look for subject directories with T1.nii.gz and T2.nii.gz files
        subject_dirs = []
        
        for item in self.data_root.iterdir():
            if item.is_dir():
                # Check for session subdirectories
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
                        # Look for label file in parent directory
                        label_file = item / "label.txt"
                        if not label_file.exists():
                            # Try to find label in session directory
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
        
        self.samples = subject_dirs
        print(f"📁 Loaded {len(self.samples)} .nii.gz samples")
    
    def _validate_samples(self):
        """Validate that all samples have required files."""
        valid_samples = []
        
        for sample in self.samples:
            # Check if all required files exist
            t1_exists = Path(sample["t1_path"]).exists()
            t2_exists = Path(sample["t2_path"]).exists()
            label_exists = Path(sample["label_path"]).exists()
            
            if t1_exists and t2_exists and label_exists:
                valid_samples.append(sample)
            else:
                print(f"⚠️  Skipping invalid sample {sample['subject_id']}: "
                      f"T1={t1_exists}, T2={t2_exists}, Label={label_exists}")
        
        self.samples = valid_samples
        print(f"✅ Validated {len(self.samples)} samples")
    
    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing:
                - t1: T1 modality tensor [1, D, H, W]
                - t2: T2 modality tensor [1, D, H, W]
                - label: Age label tensor [1]
                - subject_id: Subject identifier
                - format: Input format used
        """
        sample = self.samples[idx]
        
        # Load modalities
        t1_data = self._load_modality(sample["t1_path"], sample["format"])
        t2_data = self._load_modality(sample["t2_path"], sample["format"])
        
        # Resize data to match expected patch size if necessary
        t1_data = self._resize_volume(t1_data, self.patch_size)
        t2_data = self._resize_volume(t2_data, self.patch_size)
        
        # Load label
        label = self._load_label(sample["label_path"])
        
        # Apply transforms if specified
        if self.transform:
            t1_data = self.transform(t1_data)
            t2_data = self.transform(t2_data)
        
        if self.target_transform:
            label = self.target_transform(label)
        
        # Convert to tensors
        t1_tensor = torch.from_numpy(t1_data).float().unsqueeze(0)  # Add channel dimension
        t2_tensor = torch.from_numpy(t2_data).float().unsqueeze(0)  # Add channel dimension
        label_tensor = torch.tensor([label], dtype=torch.float32)
        
        return {
            "t1": t1_tensor,
            "t2": t2_tensor,
            "label": label_tensor,
            "subject_id": sample["subject_id"],
            "format": sample["format"]
        }
    
    def _load_modality(self, file_path: str, format_type: str) -> np.ndarray:
        """
        Load modality data from file.
        
        Args:
            file_path: Path to the modality file
            format_type: File format ("npy" or "nii.gz")
            
        Returns:
            Loaded data as numpy array
        """
        if format_type == "npy":
            return np.load(file_path)
        elif format_type == "nii.gz":
            # Load with nibabel
            img = nib.load(file_path)
            return img.get_fdata()
        else:
            raise ValueError(f"Unsupported format: {format_type}")
    
    def _load_label(self, label_path: str) -> float:
        """
        Load age label from file.
        
        Args:
            label_path: Path to the label file
            
        Returns:
            Age value as float
        """
        try:
            # Try to load as text first
            with open(label_path, 'r') as f:
                label_text = f.read().strip()
                return float(label_text)
        except (ValueError, FileNotFoundError):
            # Fallback to numpy load
            return float(np.loadtxt(label_path))
    
    def _resize_volume(self, volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
        """
        Resize volume to target size using interpolation.
        Note: Volume is already normalized from stage 1 preprocessing, so no additional normalization applied.
        
        Args:
            volume: Input volume array
            target_size: Target size (D, H, W)
            
        Returns:
            Resized volume array
        """
        import scipy.ndimage
        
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
        
        print(f"   Resized volume from {current_size} to {resized.shape} (target: {target_size})")
        return resized
    
    def _zscore_normalize(self, volume: np.ndarray) -> np.ndarray:
        """
        Apply z-score normalization to match inference pipeline.
        
        Args:
            volume: Input volume array
            
        Returns:
            Z-score normalized volume array
        """
        mean_val = np.mean(volume)
        std_val = np.std(volume)
        if std_val > 0:
            return (volume - mean_val) / std_val
        else:
            return volume - mean_val
    
    def get_sample_info(self, idx: int) -> Dict[str, str]:
        """Get information about a specific sample."""
        if idx >= len(self.samples):
            raise IndexError(f"Sample index {idx} out of range")
        
        sample = self.samples[idx]
        return {
            "subject_id": sample["subject_id"],
            "t1_path": sample["t1_path"],
            "t2_path": sample["t2_path"],
            "label_path": sample["label_path"],
            "format": sample["format"]
        }
    
    def get_statistics(self) -> Dict[str, Union[int, List[str]]]:
        """Get dataset statistics."""
        formats = [sample["format"] for sample in self.samples]
        unique_formats = list(set(formats))
        
        return {
            "total_samples": len(self.samples),
            "formats": unique_formats,
            "format_counts": {fmt: formats.count(fmt) for fmt in unique_formats}
        }


def create_task3_dataset(
    data_root: str,
    patch_size: Tuple[int, int, int],
    split: str = "train",
    **kwargs
) -> Task3Dataset:
    """
    Factory function to create a Task 3 dataset.
    
    Args:
        data_root: Root directory containing data
        patch_size: Target patch size (D, H, W)
        split: Data split ("train", "val", "test")
        **kwargs: Additional arguments passed to Task3Dataset
        
    Returns:
        Initialized Task3Dataset
    """
    return Task3Dataset(
        data_root=data_root,
        patch_size=patch_size,
        split=split,
        **kwargs
    )


if __name__ == "__main__":
    # Test dataset creation and loading
    try:
        print("🧠 Testing Task 3 Dataset...")
        
        # Test with dummy data directory structure
        test_data_root = "/tmp/task3_test_data"
        os.makedirs(test_data_root, exist_ok=True)
        
        # Create test subject
        test_subject = os.path.join(test_data_root, "test_subject")
        os.makedirs(test_subject, exist_ok=True)
        
        # Create dummy T1 and T2 data
        patch_size = [64, 64, 16]  # Small size for testing
        t1_data = np.random.randn(*patch_size).astype(np.float32)
        t2_data = np.random.randn(*patch_size).astype(np.float32)
        
        # Save as .npy files
        np.save(os.path.join(test_subject, "T1.npy"), t1_data)
        np.save(os.path.join(test_subject, "T2.npy"), t2_data)
        
        # Create label file
        with open(os.path.join(test_subject, "label.txt"), "w") as f:
            f.write("45.5")
        
        print(f"✅ Created test data in {test_data_root}")
        
        # Test dataset creation
        dataset = create_task3_dataset(
            data_root=test_data_root,
            patch_size=tuple(patch_size),
            split="train"
        )
        
        print(f"✅ Dataset created with {len(dataset)} samples")
        
        # Test sample loading
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"✅ Sample loaded successfully:")
            print(f"   T1 shape: {sample['t1'].shape}")
            print(f"   T2 shape: {sample['t2'].shape}")
            print(f"   Label: {sample['label'].item()}")
            print(f"   Subject ID: {sample['subject_id']}")
            print(f"   Format: {sample['format']}")
        
        # Get statistics
        stats = dataset.get_statistics()
        print(f"📊 Dataset statistics: {stats}")
        
        print("\n🎉 Task 3 Dataset test completed successfully!")
        
    except Exception as e:
        print(f"❌ Task 3 Dataset test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

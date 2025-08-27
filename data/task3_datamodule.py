"""
Task 3 Data Module - Training Data Management

This module implements a PyTorch Lightning DataModule for Task 3 (Brain Age Regression)
that handles data loading, splitting, and provides data loaders for training.

Key Features:
- Automatic data format detection (.npy vs .nii.gz)
- K-fold cross-validation support
- Age-stratified splitting for regression
- Training/validation/test splits
- Batch generation and augmentation
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path

import lightning as L
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer

# Import configuration and dataset
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from config import get_task3_config, get_task3_hyperparams
from .task3_dataset import Task3Dataset, create_task3_dataset


class Task3DataModule(L.LightningDataModule):
    """
    Task 3 DataModule for brain age regression with dual-modality T1/T2 support.
    
    Handles data loading, splitting, and provides data loaders for training,
    validation, and testing with support for k-fold cross-validation.
    """
    
    def __init__(
        self,
        data_root: str,
        patch_size: Tuple[int, int, int],
        batch_size: int = 2,
        num_workers: int = 4,
        k_folds: int = 5,
        fold_index: int = 0,
        val_split: float = 0.2,
        test_split: float = 0.1,
        stratified_splitting: bool = True,
        random_seed: int = 42,
        input_format: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Task 3 DataModule.
        
        Args:
            data_root: Root directory containing data
            patch_size: Target patch size (D, H, W)
            batch_size: Batch size for training
            num_workers: Number of worker processes for data loading
            k_folds: Number of folds for cross-validation
            fold_index: Current fold index (0 to k_folds-1)
            val_split: Validation split ratio
            test_split: Test split ratio
            stratified_splitting: Whether to use age-stratified splitting
            random_seed: Random seed for reproducibility
            input_format: Force specific input format ("auto" for detection)
            **kwargs: Additional arguments
        """
        super().__init__()
        
        # Load configuration
        self.config = get_task3_config()
        self.hyperparams = get_task3_hyperparams()
        
        # Store parameters
        self.data_root = data_root
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.k_folds = k_folds
        self.fold_index = fold_index
        self.val_split = val_split
        self.test_split = test_split
        self.stratified_splitting = stratified_splitting
        self.random_seed = random_seed
        self.input_format = input_format or "auto"
        
        # Validate parameters
        self._validate_parameters()
        
        # Initialize data attributes
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
        # Set random seed
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        
        print(f"✅ Task3DataModule initialized:")
        print(f"   Data root: {data_root}")
        print(f"   Patch size: {patch_size}")
        print(f"   Batch size: {batch_size}")
        print(f"   K-folds: {k_folds}, Current fold: {fold_index}")
        print(f"   Stratified splitting: {stratified_splitting}")
    
    def _validate_parameters(self):
        """Validate input parameters."""
        if not os.path.exists(self.data_root):
            raise FileNotFoundError(f"Data root directory not found: {self.data_root}")
        
        if self.k_folds < 2:
            raise ValueError("K-folds must be at least 2")
        
        if not 0 <= self.fold_index < self.k_folds:
            raise ValueError(f"Fold index {self.fold_index} must be in range [0, {self.k_folds})")
        
        if not 0 < self.val_split < 1:
            raise ValueError("Validation split must be between 0 and 1")
        
        if not 0 < self.test_split < 1:
            raise ValueError("Test split must be between 0 and 1")
        
        if self.val_split + self.test_split >= 1:
            raise ValueError("Validation + test split must be less than 1")
    
    def setup(self, stage: Optional[str] = None):
        """
        Set up datasets for training, validation, and testing.
        
        Args:
            stage: Current stage ("fit", "validate", "test", or None for all)
        """
        print(f"🔧 Setting up Task 3 DataModule for stage: {stage}")
        
        if stage == "fit" or stage is None:
            # Load full dataset
            full_dataset = create_task3_dataset(
                data_root=self.data_root,
                patch_size=self.patch_size,
                split="train",
                input_format=self.input_format
            )
            
            # Get age labels for stratified splitting
            age_labels = self._extract_age_labels(full_dataset)
            
            # Create k-fold splits
            train_indices, val_indices = self._create_kfold_split(
                len(full_dataset), age_labels
            )
            
            # Split dataset
            self.train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
            self.val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
            
            print(f"✅ Training set: {len(self.train_dataset)} samples")
            print(f"✅ Validation set: {len(self.val_dataset)} samples")
            
            # Print age statistics
            self._print_age_statistics(full_dataset, train_indices, val_indices)
        
        if stage == "test" or stage is None:
            # For testing, we'll use the validation set as test set
            # In a real scenario, you might have a separate test set
            if self.test_dataset is None:
                self.test_dataset = self.val_dataset
                print(f"✅ Test set: {len(self.test_dataset)} samples (using validation set)")
    
    def _extract_age_labels(self, dataset: Task3Dataset) -> np.ndarray:
        """Extract age labels from dataset for stratified splitting."""
        age_labels = []
        for i in range(len(dataset)):
            sample = dataset[i]
            age_labels.append(sample["label"].item())
        
        return np.array(age_labels)
    
    def _create_kfold_split(
        self, 
        n_samples: int, 
        age_labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create k-fold split with age stratification.
        
        Args:
            n_samples: Total number of samples
            age_labels: Age labels for stratification
            
        Returns:
            Tuple of (train_indices, val_indices)
        """
        if self.stratified_splitting:
            # Use age-stratified k-fold for regression
            # Discretize ages into bins for stratification
            n_bins = min(10, len(age_labels) // 5)  # Ensure enough samples per bin
            if n_bins < 2:
                n_bins = 2
            
            discretizer = KBinsDiscretizer(
                n_bins=n_bins, 
                encode='ordinal', 
                strategy='quantile'
            )
            
            try:
                age_bins = discretizer.fit_transform(age_labels.reshape(-1, 1)).flatten()
                kfold = StratifiedKFold(
                    n_splits=self.k_folds, 
                    shuffle=True, 
                    random_state=self.random_seed
                )
                
                # Get the split for current fold
                splits = list(kfold.split(np.arange(n_samples), age_bins))
                train_indices, val_indices = splits[self.fold_index]
                
                print(f"   Age-stratified k-fold split created (fold {self.fold_index + 1}/{self.k_folds})")
                
            except Exception as e:
                print(f"⚠️  Age stratification failed: {e}, falling back to regular k-fold")
                # Fallback to regular k-fold
                kfold = KFold(
                    n_splits=self.k_folds, 
                    shuffle=True, 
                    random_state=self.random_seed
                )
                splits = list(kfold.split(np.arange(n_samples)))
                train_indices, val_indices = splits[self.fold_index]
        else:
            # Regular k-fold without stratification
            kfold = KFold(
                n_splits=self.k_folds, 
                shuffle=True, 
                random_state=self.random_seed
            )
            splits = list(kfold.split(np.arange(n_samples)))
            train_indices, val_indices = splits[self.fold_index]
        
        return train_indices, val_indices
    
    def _print_age_statistics(
        self, 
        full_dataset: Task3Dataset, 
        train_indices: np.ndarray, 
        val_indices: np.ndarray
    ):
        """Print age statistics for train and validation sets."""
        train_ages = [full_dataset[i]["label"].item() for i in train_indices]
        val_ages = [full_dataset[i]["label"].item() for i in val_indices]
        
        print(f"📊 Age Statistics:")
        print(f"   Training: {len(train_ages)} samples, "
              f"mean={np.mean(train_ages):.1f}±{np.std(train_ages):.1f}, "
              f"range=[{np.min(train_ages):.1f}, {np.max(train_ages):.1f}]")
        print(f"   Validation: {len(val_ages)} samples, "
              f"mean={np.mean(val_ages):.1f}±{np.std(val_ages):.1f}, "
              f"range=[{np.min(val_ages):.1f}, {np.max(val_ages):.1f}]")
    
    def train_dataloader(self) -> DataLoader:
        """Return training data loader."""
        if self.train_dataset is None:
            raise RuntimeError("Dataset not set up. Call setup() first.")
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def val_dataloader(self) -> DataLoader:
        """Return validation data loader."""
        if self.val_dataset is None:
            raise RuntimeError("Dataset not set up. Call setup() first.")
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def test_dataloader(self) -> DataLoader:
        """Return test data loader."""
        if self.test_dataset is None:
            raise RuntimeError("Dataset not set up. Call setup() first.")
        
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def get_dataset_info(self) -> Dict[str, Union[int, str, List[str]]]:
        """Get information about the datasets."""
        info = {
            "data_root": self.data_root,
            "patch_size": self.patch_size,
            "batch_size": self.batch_size,
            "k_folds": self.k_folds,
            "current_fold": self.fold_index + 1,
            "stratified_splitting": self.stratified_splitting,
            "random_seed": self.random_seed
        }
        
        if self.train_dataset is not None:
            info["train_samples"] = len(self.train_dataset)
        if self.val_dataset is not None:
            info["val_samples"] = len(self.val_dataset)
        if self.test_dataset is not None:
            info["test_samples"] = len(self.test_dataset)
        
        return info


def create_task3_datamodule(
    data_root: str,
    patch_size: Tuple[int, int, int],
    **kwargs
) -> Task3DataModule:
    """
    Factory function to create a Task 3 DataModule.
    
    Args:
        data_root: Root directory containing data
        patch_size: Target patch size (D, H, W)
        **kwargs: Additional arguments passed to Task3DataModule
        
    Returns:
        Initialized Task3DataModule
    """
    return Task3DataModule(
        data_root=data_root,
        patch_size=patch_size,
        **kwargs
    )


if __name__ == "__main__":
    # Test DataModule creation and setup
    try:
        print("🧠 Testing Task 3 DataModule...")
        
        # Test with dummy data directory structure
        test_data_root = "/tmp/task3_test_data"
        os.makedirs(test_data_root, exist_ok=True)
        
        # Create multiple test subjects for k-fold testing
        n_subjects = 10
        for i in range(n_subjects):
            test_subject = os.path.join(test_data_root, f"subject_{i:02d}")
            os.makedirs(test_subject, exist_ok=True)
            
            # Create dummy T1 and T2 data
            patch_size = [64, 64, 16]  # Small size for testing
            t1_data = np.random.randn(*patch_size).astype(np.float32)
            t2_data = np.random.randn(*patch_size).astype(np.float32)
            
            # Save as .npy files
            np.save(os.path.join(test_subject, "T1.npy"), t1_data)
            np.save(os.path.join(test_subject, "T2.npy"), t2_data)
            
            # Create label file with random age (20-80)
            age = np.random.uniform(20, 80)
            with open(os.path.join(test_subject, "label.txt"), "w") as f:
                f.write(f"{age:.1f}")
        
        print(f"✅ Created {n_subjects} test subjects in {test_data_root}")
        
        # Test DataModule creation
        datamodule = create_task3_datamodule(
            data_root=test_data_root,
            patch_size=tuple(patch_size),
            batch_size=2,
            k_folds=5,
            fold_index=0,
            stratified_splitting=True
        )
        
        print(f"✅ DataModule created successfully")
        
        # Test setup
        datamodule.setup(stage="fit")
        
        # Test data loaders
        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader()
        
        print(f"✅ Data loaders created:")
        print(f"   Training batches: {len(train_loader)}")
        print(f"   Validation batches: {len(val_loader)}")
        
        # Test batch loading
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx == 0:  # Just test first batch
                print(f"✅ First training batch loaded:")
                print(f"   T1 shape: {batch['t1'].shape}")
                print(f"   T2 shape: {batch['t2'].shape}")
                print(f"   Labels: {batch['label'].flatten().tolist()}")
                print(f"   Subject IDs: {batch['subject_id']}")
                break
        
        # Get dataset info
        info = datamodule.get_dataset_info()
        print(f"📊 DataModule info: {info}")
        
        print("\n🎉 Task 3 DataModule test completed successfully!")
        
    except Exception as e:
        print(f"❌ Task 3 DataModule test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

"""
Task 3 K-Fold Utilities - Enhanced Cross-Validation

This module provides enhanced k-fold cross-validation utilities specifically designed
for Task 3 (Brain Age Regression) with proper age-stratified splitting.

Key Features:
- Age-stratified k-fold splitting for regression
- Deterministic splits with configurable random seeds
- Support for different stratification strategies
- Validation of split quality and balance
- Integration with Task 3 configuration
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import logging

# Import configuration
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from config import get_task3_config, get_task3_hyperparams


class Task3KFoldManager:
    """
    Enhanced K-Fold Manager for Task 3 Brain Age Regression.
    
    Provides age-stratified splitting, split validation, and quality metrics
    to ensure balanced and representative cross-validation splits.
    """
    
    def __init__(
        self,
        k_folds: int = 5,
        stratified: bool = True,
        random_seed: int = 42,
        age_bins: int = 10,
        min_samples_per_bin: int = 3,
        validation_split: float = 0.2,
        test_split: float = 0.1
    ):
        """
        Initialize Task 3 K-Fold Manager.
        
        Args:
            k_folds: Number of folds for cross-validation
            stratified: Whether to use age-stratified splitting
            random_seed: Random seed for reproducible splits
            age_bins: Number of age bins for stratification
            min_samples_per_bin: Minimum samples required per age bin
            validation_split: Validation split ratio within each fold
            test_split: Test split ratio (if separate test set)
        """
        # Load configuration
        self.config = get_task3_config()
        self.hyperparams = get_task3_hyperparams()
        
        # Store parameters
        self.k_folds = k_folds
        self.stratified = stratified
        self.random_seed = random_seed
        self.age_bins = age_bins
        self.min_samples_per_bin = min_samples_per_bin
        self.validation_split = validation_split
        self.test_split = test_split
        
        # Validate parameters
        self._validate_parameters()
        
        # Initialize state
        self.splits = {}
        self.age_statistics = {}
        self.split_quality_metrics = {}
        
        # Set random seed
        np.random.seed(random_seed)
        
        print(f"✅ Task3KFoldManager initialized:")
        print(f"   K-folds: {k_folds}")
        print(f"   Stratified: {stratified}")
        print(f"   Age bins: {age_bins}")
        print(f"   Random seed: {random_seed}")
    
    def _validate_parameters(self):
        """Validate input parameters."""
        if self.k_folds < 2:
            raise ValueError("K-folds must be at least 2")
        
        if self.age_bins < 2:
            raise ValueError("Age bins must be at least 2")
        
        if self.min_samples_per_bin < 1:
            raise ValueError("Minimum samples per bin must be at least 1")
        
        if not 0 < self.validation_split < 1:
            raise ValueError("Validation split must be between 0 and 1")
        
        if not 0 < self.test_split < 1:
            raise ValueError("Test split must be between 0 and 1")
        
        if self.validation_split + self.test_split >= 1:
            raise ValueError("Validation + test split must be less than 1")
    
    def create_splits(
        self, 
        subject_ids: List[str], 
        age_labels: List[float],
        validate_splits: bool = True
    ) -> Dict[int, Dict[str, List[int]]]:
        """
        Create k-fold splits with age stratification.
        
        Args:
            subject_ids: List of subject identifiers
            age_labels: List of age labels corresponding to subjects
            validate_splits: Whether to validate split quality
            
        Returns:
            Dictionary mapping fold index to train/val/test indices
        """
        n_samples = len(subject_ids)
        age_labels = np.array(age_labels)
        
        print(f"🔧 Creating {self.k_folds}-fold splits for {n_samples} subjects...")
        
        # Validate input
        if len(subject_ids) != len(age_labels):
            raise ValueError("Subject IDs and age labels must have same length")
        
        if n_samples < self.k_folds * self.min_samples_per_bin:
            raise ValueError(f"Insufficient samples for {self.k_folds}-fold with {self.min_samples_per_bin} per bin")
        
        # Create age bins for stratification
        if self.stratified:
            age_bins = self._create_age_bins(age_labels)
            print(f"   Age stratification: {len(np.unique(age_bins))} bins created")
        else:
            age_bins = None
            print(f"   No stratification: using regular k-fold")
        
        # Create k-fold splits
        splits = self._create_kfold_splits(n_samples, age_bins)
        
        # Validate splits if requested
        if validate_splits:
            self._validate_splits(splits, age_labels)
        
        # Store splits and statistics
        self.splits = splits
        self._compute_split_statistics(splits, age_labels)
        
        print(f"✅ K-fold splits created successfully")
        return splits
    
    def _create_age_bins(self, age_labels: np.ndarray) -> np.ndarray:
        """
        Create age bins for stratification.
        
        Args:
            age_labels: Array of age values
            
        Returns:
            Array of age bin indices
        """
        # Determine optimal number of bins
        n_bins = min(self.age_bins, len(age_labels) // self.min_samples_per_bin)
        if n_bins < 2:
            n_bins = 2
            print(f"⚠️  Warning: Reduced age bins to {n_bins} due to insufficient samples")
        
        # Create quantile-based bins for balanced distribution
        try:
            discretizer = KBinsDiscretizer(
                n_bins=n_bins,
                encode='ordinal',
                strategy='quantile'
            )
            age_bins = discretizer.fit_transform(age_labels.reshape(-1, 1)).flatten()
            
            # Ensure each bin has sufficient samples
            unique_bins, bin_counts = np.unique(age_bins, return_counts=True)
            min_bin_count = bin_counts.min()
            
            if min_bin_count < self.min_samples_per_bin:
                print(f"⚠️  Warning: Some age bins have only {min_bin_count} samples")
            
            return age_bins
            
        except Exception as e:
            print(f"⚠️  Age stratification failed: {e}, falling back to regular k-fold")
            return None
    
    def _create_kfold_splits(
        self, 
        n_samples: int, 
        age_bins: Optional[np.ndarray]
    ) -> Dict[int, Dict[str, List[int]]]:
        """
        Create k-fold splits using appropriate strategy.
        
        Args:
            n_samples: Total number of samples
            age_bins: Age bin indices for stratification (if None, use regular k-fold)
            
        Returns:
            Dictionary of splits
        """
        splits = {}
        
        if self.stratified and age_bins is not None:
            # Use stratified k-fold
            kfold = StratifiedKFold(
                n_splits=self.k_folds,
                shuffle=True,
                random_state=self.random_seed
            )
            
            # Create splits
            for fold_idx, (train_val_indices, test_indices) in enumerate(kfold.split(np.arange(n_samples), age_bins)):
                # Further split train_val into train and validation
                n_train_val = len(train_val_indices)
                n_val = max(1, int(n_train_val * self.validation_split))
                
                # Shuffle train_val indices for random train/val split
                np.random.shuffle(train_val_indices)
                
                train_indices = train_val_indices[n_val:]
                val_indices = train_val_indices[:n_val]
                
                splits[fold_idx] = {
                    "train": train_indices.tolist(),
                    "val": val_indices.tolist(),
                    "test": test_indices.tolist()
                }
        else:
            # Use regular k-fold
            kfold = KFold(
                n_splits=self.k_folds,
                shuffle=True,
                random_state=self.random_seed
            )
            
            # Create splits
            for fold_idx, (train_val_indices, test_indices) in enumerate(kfold.split(np.arange(n_samples))):
                # Further split train_val into train and validation
                n_train_val = len(train_val_indices)
                n_val = max(1, int(n_train_val * self.validation_split))
                
                # Shuffle train_val indices for random train/val split
                np.random.shuffle(train_val_indices)
                
                train_indices = train_val_indices[n_val:]
                val_indices = train_val_indices[:n_val]
                
                splits[fold_idx] = {
                    "train": train_indices.tolist(),
                    "val": val_indices.tolist(),
                    "test": test_indices.tolist()
                }
        
        return splits
    
    def _validate_splits(
        self, 
        splits: Dict[int, Dict[str, List[int]]], 
        age_labels: np.ndarray
    ):
        """
        Validate the quality of created splits.
        
        Args:
            splits: Dictionary of splits to validate
            age_labels: Age labels for validation
        """
        print(f"🔍 Validating split quality...")
        
        validation_results = {}
        
        for fold_idx, split in splits.items():
            fold_metrics = {}
            
            # Extract ages for each split
            train_ages = age_labels[split["train"]]
            val_ages = age_labels[split["val"]]
            test_ages = age_labels[split["test"]]
            
            # Compute age statistics
            fold_metrics["train"] = {
                "count": len(train_ages),
                "mean": float(np.mean(train_ages)),
                "std": float(np.std(train_ages)),
                "min": float(np.min(train_ages)),
                "max": float(np.max(train_ages))
            }
            
            fold_metrics["val"] = {
                "count": len(val_ages),
                "mean": float(np.mean(val_ages)),
                "std": float(np.std(val_ages)),
                "min": float(np.min(val_ages)),
                "max": float(np.max(val_ages))
            }
            
            fold_metrics["test"] = {
                "count": len(test_ages),
                "mean": float(np.mean(test_ages)),
                "std": float(np.std(test_ages)),
                "min": float(np.min(test_ages)),
                "max": float(np.max(test_ages))
            }
            
            # Compute balance metrics
            fold_metrics["balance"] = {
                "age_mean_diff": abs(fold_metrics["train"]["mean"] - fold_metrics["val"]["mean"]),
                "age_std_ratio": fold_metrics["val"]["std"] / fold_metrics["train"]["std"] if fold_metrics["train"]["std"] > 0 else 0,
                "size_ratio": len(val_ages) / len(train_ages) if len(train_ages) > 0 else 0
            }
            
            validation_results[fold_idx] = fold_metrics
        
        # Store validation results
        self.split_quality_metrics = validation_results
        self._validation_results = validation_results  # For compatibility with tests
        
        # Print summary
        self._print_validation_summary(validation_results)
    
    def _print_validation_summary(self, validation_results: Dict[int, Dict[str, Any]]):
        """Print summary of split validation results."""
        print(f"📊 Split Validation Summary:")
        
        for fold_idx, metrics in validation_results.items():
            train_mean = metrics["train"]["mean"]
            val_mean = metrics["val"]["mean"]
            age_diff = metrics["balance"]["age_mean_diff"]
            
            print(f"   Fold {fold_idx + 1}:")
            print(f"     Train: {metrics['train']['count']} samples, age={train_mean:.1f}±{metrics['train']['std']:.1f}")
            print(f"     Val: {metrics['val']['count']} samples, age={val_mean:.1f}±{metrics['val']['std']:.1f}")
            print(f"     Age difference: {age_diff:.1f} years")
            print(f"     Balance score: {metrics['balance']['age_std_ratio']:.2f}")
    
    def _compute_split_statistics(self, splits: Dict[int, Dict[str, List[int]]], age_labels: np.ndarray):
        """Compute comprehensive statistics for all splits."""
        all_stats = {}
        
        for fold_idx, split in splits.items():
            fold_stats = {}
            
            for split_name, indices in split.items():
                ages = age_labels[indices]
                fold_stats[split_name] = {
                    "count": len(ages),
                    "mean": float(np.mean(ages)),
                    "std": float(np.std(ages)),
                    "min": float(np.min(ages)),
                    "max": float(np.max(ages)),
                    "q25": float(np.percentile(ages, 25)),
                    "q50": float(np.percentile(ages, 50)),
                    "q75": float(np.percentile(ages, 75))
                }
            
            all_stats[fold_idx] = fold_stats
        
        self.age_statistics = all_stats
    
    def get_fold_split(self, fold_index: int) -> Dict[str, List[int]]:
        """
        Get the split for a specific fold.
        
        Args:
            fold_index: Index of the fold to retrieve
            
        Returns:
            Dictionary with train/val/test indices
        """
        if fold_index not in self.splits:
            raise ValueError(f"Fold {fold_index} not found. Available folds: {list(self.splits.keys())}")
        
        return self.splits[fold_index]
    
    def get_all_splits(self) -> Dict[int, Dict[str, List[int]]]:
        """Get all created splits."""
        return self.splits.copy()
    
    def get_split_statistics(self) -> Dict[int, Dict[str, Any]]:
        """Get comprehensive statistics for all splits."""
        return self.age_statistics.copy()
    
    def get_quality_metrics(self) -> Dict[int, Dict[str, Any]]:
        """Get quality metrics for all splits."""
        return self.split_quality_metrics.copy()
    
    def save_splits(self, filepath: str):
        """
        Save splits to a JSON file.
        
        Args:
            filepath: Path to save the splits
        """
        output_data = {
            "metadata": {
                "k_folds": self.k_folds,
                "stratified": self.stratified,
                "random_seed": self.random_seed,
                "age_bins": self.age_bins,
                "validation_split": self.validation_split,
                "test_split": self.test_split
            },
            "splits": self.splits,
            "statistics": self.age_statistics,
            "quality_metrics": self.split_quality_metrics
        }
        
        with open(filepath, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"💾 Splits saved to: {filepath}")
    
    def load_splits(self, filepath: str):
        """
        Load splits from a JSON file.
        
        Args:
            filepath: Path to load the splits from
            
        Returns:
            Loaded splits dictionary
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Validate loaded data
        required_keys = ["metadata", "splits", "statistics", "quality_metrics"]
        for key in required_keys:
            if key not in data:
                raise ValueError(f"Missing required key in splits file: {key}")
        
        # Load data
        self.splits = data["splits"]
        self.age_statistics = data["statistics"]
        self.split_quality_metrics = data["quality_metrics"]
        
        # Convert string keys back to integers for splits
        self.splits = {int(k): v for k, v in self.splits.items()}
        self.age_statistics = {int(k): v for k, v in self.age_statistics.items()}
        self.split_quality_metrics = {int(k): v for k, v in self.split_quality_metrics.items()}
        
        # Store validation results for compatibility
        self._validation_results = self.split_quality_metrics
        
        # Update metadata
        metadata = data["metadata"]
        self.k_folds = metadata["k_folds"]
        self.stratified = metadata["stratified"]
        self.random_seed = metadata["random_seed"]
        self.age_bins = metadata["age_bins"]
        self.validation_split = metadata["validation_split"]
        self.test_split = metadata["test_split"]
        
        print(f"📂 Splits loaded from: {filepath}")
        return self.splits
    
    def plot_split_distributions(self, save_path: Optional[str] = None):
        """
        Plot age distributions across all splits.
        
        Args:
            save_path: Optional path to save the plot
        """
        if not self.age_statistics:
            print("⚠️  No split statistics available. Create splits first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f"Task 3 K-Fold Split Distributions ({self.k_folds} folds)", fontsize=16)
        
        # Age distribution by fold
        for fold_idx in range(self.k_folds):
            if fold_idx in self.age_statistics:
                stats = self.age_statistics[fold_idx]
                
                # Extract ages for plotting
                ages = []
                labels = []
                for split_name in ["train", "val", "test"]:
                    if split_name in stats:
                        ages.append(stats[split_name]["mean"])
                        labels.append(f"{split_name.capitalize()}\n{stats[split_name]['count']} samples")
                
                # Plot age means
                axes[0, 0].bar([f"Fold {fold_idx + 1}\n{labels[i]}" for i in range(len(ages))], 
                              ages, alpha=0.7, label=f"Fold {fold_idx + 1}")
        
        axes[0, 0].set_title("Age Distribution by Fold")
        axes[0, 0].set_ylabel("Mean Age (years)")
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Age range comparison
        for fold_idx in range(self.k_folds):
            if fold_idx in self.age_statistics:
                stats = self.age_statistics[fold_idx]
                
                # Plot age ranges
                for split_name in ["train", "val", "test"]:
                    if split_name in stats:
                        age_min = stats[split_name]["min"]
                        age_max = stats[split_name]["max"]
                        age_mean = stats[split_name]["mean"]
                        
                        axes[0, 1].errorbar(f"Fold {fold_idx + 1}", age_mean, 
                                          yerr=[[age_mean - age_min], [age_max - age_mean]], 
                                          fmt='o', alpha=0.7, label=f"{split_name.capitalize()}")
        
        axes[0, 1].set_title("Age Range by Fold")
        axes[0, 1].set_ylabel("Age (years)")
        
        # Balance metrics
        balance_metrics = []
        fold_labels = []
        for fold_idx in range(self.k_folds):
            if fold_idx in self.split_quality_metrics:
                metrics = self.split_quality_metrics[fold_idx]["balance"]
                balance_metrics.append(metrics["age_mean_diff"])
                fold_labels.append(f"Fold {fold_idx + 1}")
        
        axes[1, 0].bar(fold_labels, balance_metrics, alpha=0.7)
        axes[1, 0].set_title("Age Mean Difference (Train vs Val)")
        axes[1, 0].set_ylabel("Age Difference (years)")
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Sample count distribution
        sample_counts = []
        for fold_idx in range(self.k_folds):
            if fold_idx in self.age_statistics:
                stats = self.age_statistics[fold_idx]
                sample_counts.append([
                    stats["train"]["count"],
                    stats["val"]["count"],
                    stats["test"]["count"]
                ])
        
        sample_counts = np.array(sample_counts)
        x = np.arange(self.k_folds)
        width = 0.25
        
        axes[1, 1].bar(x - width, sample_counts[:, 0], width, label='Train', alpha=0.7)
        axes[1, 1].bar(x, sample_counts[:, 1], width, label='Validation', alpha=0.7)
        axes[1, 1].bar(x + width, sample_counts[:, 2], width, label='Test', alpha=0.7)
        
        axes[1, 1].set_title("Sample Count Distribution")
        axes[1, 1].set_xlabel("Fold")
        axes[1, 1].set_ylabel("Sample Count")
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels([f"Fold {i+1}" for i in range(self.k_folds)])
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Plot saved to: {save_path}")
        
        plt.show()


def create_task3_kfold_manager(
    k_folds: int = 5,
    stratified: bool = True,
    **kwargs
) -> Task3KFoldManager:
    """
    Factory function to create a Task 3 K-Fold Manager.
    
    Args:
        k_folds: Number of folds for cross-validation
        stratified: Whether to use age-stratified splitting
        **kwargs: Additional arguments passed to Task3KFoldManager
        
    Returns:
        Initialized Task3KFoldManager
    """
    return Task3KFoldManager(
        k_folds=k_folds,
        stratified=stratified,
        **kwargs
    )


if __name__ == "__main__":
    # Test K-Fold Manager creation and functionality
    try:
        print("🧠 Testing Task 3 K-Fold Manager...")
        
        # Create test data
        n_subjects = 50
        subject_ids = [f"subject_{i:03d}" for i in range(n_subjects)]
        age_labels = np.random.normal(61.87, 15.09, n_subjects)  # Task 3 age distribution
        age_labels = np.clip(age_labels, 20, 100)  # Realistic age range
        
        print(f"✅ Created test data: {n_subjects} subjects, ages {age_labels.min():.1f}-{age_labels.max():.1f}")
        
        # Test K-Fold Manager
        kfold_manager = create_task3_kfold_manager(
            k_folds=5,
            stratified=True,
            random_seed=42,
            age_bins=8
        )
        
        print(f"✅ K-Fold Manager created successfully")
        
        # Create splits
        splits = kfold_manager.create_splits(subject_ids, age_labels, validate_splits=True)
        
        print(f"✅ K-Fold splits created: {len(splits)} folds")
        
        # Test individual fold retrieval
        fold_0 = kfold_manager.get_fold_split(0)
        print(f"✅ Fold 0 retrieved: train={len(fold_0['train'])}, val={len(fold_0['val'])}, test={len(fold_0['test'])}")
        
        # Get statistics
        stats = kfold_manager.get_split_statistics()
        print(f"✅ Split statistics computed for {len(stats)} folds")
        
        # Get quality metrics
        quality = kfold_manager.get_quality_metrics()
        print(f"✅ Quality metrics computed for {len(quality)} folds")
        
        # Test save/load functionality
        test_file = "/tmp/task3_kfold_splits.json"
        kfold_manager.save_splits(test_file)
        
        # Create new manager and load splits
        new_manager = create_task3_kfold_manager()
        new_manager.load_splits(test_file)
        
        print(f"✅ Save/load functionality tested successfully")
        
        # Clean up
        os.remove(test_file)
        
        print("\n🎉 Task 3 K-Fold Manager test completed successfully!")
        
    except Exception as e:
        print(f"❌ Task 3 K-Fold Manager test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

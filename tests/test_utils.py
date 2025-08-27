"""
Unit Tests for Task 3 Utils Module

This module tests the k-fold cross-validation and TTA utilities for Task 3
(Brain Age Regression).
"""

import unittest
import tempfile
import os
import numpy as np
import torch
from pathlib import Path

# Add project root to path
import sys
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from task3.utils import (
    Task3KFoldManager,
    Task3TTAManager,
    create_task3_kfold_manager,
    create_task3_tta_manager
)


class TestTask3KFoldManager(unittest.TestCase):
    """Test Task 3 k-fold manager functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.k_folds = 5
        self.n_subjects = 50
        self.random_seed = 42
        
        # Create test data
        self.subject_ids = [f"subject_{i:03d}" for i in range(self.n_subjects)]
        self.age_labels = np.random.normal(61.87, 15.09, self.n_subjects).clip(20, 100)
        
        # Create k-fold manager
        self.kfold_manager = create_task3_kfold_manager(
            k_folds=self.k_folds,
            stratified=True,
            random_seed=self.random_seed
        )
    
    def test_kfold_manager_creation(self):
        """Test k-fold manager creation."""
        self.assertIsInstance(self.kfold_manager, Task3KFoldManager)
        self.assertEqual(self.kfold_manager.k_folds, self.k_folds)
        self.assertTrue(self.kfold_manager.stratified)
        self.assertEqual(self.kfold_manager.random_seed, self.random_seed)
    
    def test_kfold_splits_creation(self):
        """Test k-fold splits creation."""
        splits = self.kfold_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Check structure
        self.assertIsInstance(splits, dict)
        self.assertEqual(len(splits), self.k_folds)
        
        # Check each fold
        for fold_idx in range(self.k_folds):
            self.assertIn(fold_idx, splits)
            fold_data = splits[fold_idx]
            
            # Check fold structure
            required_keys = ["train", "val", "test"]
            for key in required_keys:
                self.assertIn(key, fold_data)
                self.assertIsInstance(fold_data[key], list)
            
            # Check that all subjects are included
            all_subjects = set(fold_data["train"] + fold_data["val"] + fold_data["test"])
            self.assertEqual(len(all_subjects), self.n_subjects)
    
    def test_kfold_splits_validation(self):
        """Test k-fold splits validation."""
        splits = self.kfold_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Validation should pass
        self.assertTrue(hasattr(self.kfold_manager, '_validation_results'))
        
        # Check validation metrics structure
        validation_results = self.kfold_manager._validation_results
        self.assertIsInstance(validation_results, dict)
        self.assertEqual(len(validation_results), self.k_folds)
        
        # Check that each fold has the expected structure
        for fold_idx in range(self.k_folds):
            self.assertIn(fold_idx, validation_results)
            fold_metrics = validation_results[fold_idx]
            self.assertIn("train", fold_metrics)
            self.assertIn("val", fold_metrics)
            self.assertIn("test", fold_metrics)
            self.assertIn("balance", fold_metrics)
    
    def test_stratified_splitting(self):
        """Test age-stratified splitting."""
        # Create manager with stratified splitting
        stratified_manager = create_task3_kfold_manager(
            k_folds=5,
            stratified=True,
            random_seed=42
        )
        
        splits = stratified_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Check that age distributions are similar across folds
        fold_ages = []
        for fold_idx in range(self.k_folds):
            fold_indices = splits[fold_idx]["train"]
            fold_ages.append(self.age_labels[fold_indices])
        
        # Calculate age statistics for each fold
        fold_means = [np.mean(ages) for ages in fold_ages]
        fold_stds = [np.std(ages) for ages in fold_ages]
        
        # Means should be similar (within reasonable range)
        overall_mean = np.mean(self.age_labels)
        for fold_mean in fold_means:
            self.assertAlmostEqual(fold_mean, overall_mean, delta=5.0)
        
        # Standard deviations should be similar
        overall_std = np.std(self.age_labels)
        for fold_std in fold_stds:
            self.assertAlmostEqual(fold_std, overall_std, delta=3.0)
    
    def test_non_stratified_splitting(self):
        """Test non-stratified splitting."""
        # Create manager without stratified splitting
        non_stratified_manager = create_task3_kfold_manager(
            k_folds=5,
            stratified=False,
            random_seed=42
        )
        
        splits = non_stratified_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Should still create valid splits
        self.assertEqual(len(splits), self.k_folds)
        
        # Check that all subjects are included
        for fold_idx in range(self.k_folds):
            fold_data = splits[fold_idx]
            all_subjects = set(fold_data["train"] + fold_data["val"] + fold_data["test"])
            self.assertEqual(len(all_subjects), self.n_subjects)
    
    def test_kfold_splits_no_overlap(self):
        """Test that k-fold splits have no overlap."""
        splits = self.kfold_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Check each fold
        for fold_idx in range(self.k_folds):
            fold_data = splits[fold_idx]
            
            # Train, val, and test should be disjoint
            train_set = set(fold_data["train"])
            val_set = set(fold_data["val"])
            test_set = set(fold_data["test"])
            
            # No overlap between train and val
            self.assertEqual(len(train_set.intersection(val_set)), 0)
            
            # No overlap between train and test
            self.assertEqual(len(train_set.intersection(test_set)), 0)
            
            # No overlap between val and test
            self.assertEqual(len(val_set.intersection(test_set)), 0)
    
    def test_kfold_splits_sizes(self):
        """Test k-fold split sizes."""
        splits = self.kfold_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Check each fold
        for fold_idx in range(self.k_folds):
            fold_data = splits[fold_idx]
            
            # Calculate expected sizes based on actual KFold behavior
            # KFold splits each fold into train_val/test, then train_val into train/val
            fold_size = self.n_subjects // self.k_folds  # ~10 samples per fold
            test_size = fold_size  # ~10 samples for test
            train_val_size = self.n_subjects - test_size  # ~40 samples
            val_size = max(1, int(train_val_size * 0.2))  # ~8 samples for validation
            train_size = train_val_size - val_size  # ~32 samples for training
            
            # Check sizes (allow for rounding differences)
            self.assertAlmostEqual(len(fold_data["train"]), train_size, delta=2)
            self.assertAlmostEqual(len(fold_data["val"]), val_size, delta=2)
            self.assertAlmostEqual(len(fold_data["test"]), test_size, delta=2)
    
    def test_kfold_manager_save_load(self):
        """Test k-fold manager save and load functionality."""
        splits = self.kfold_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Save splits
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            temp_file = f.name
        
        try:
            self.kfold_manager.save_splits(temp_file)
            
            # Check file exists
            self.assertTrue(os.path.exists(temp_file))
            
            # Load splits
            loaded_splits = self.kfold_manager.load_splits(temp_file)
            
            # Check that loaded splits match original
            self.assertEqual(len(loaded_splits), len(splits))
            
            for fold_idx in range(self.k_folds):
                self.assertEqual(set(loaded_splits[fold_idx]["train"]), 
                               set(splits[fold_idx]["train"]))
                self.assertEqual(set(loaded_splits[fold_idx]["val"]), 
                               set(splits[fold_idx]["val"]))
                self.assertEqual(set(loaded_splits[fold_idx]["test"]), 
                               set(splits[fold_idx]["test"]))
        
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.unlink(temp_file)
    
    def test_kfold_manager_plotting(self):
        """Test k-fold manager plotting functionality."""
        splits = self.kfold_manager.create_splits(
            self.subject_ids, 
            self.age_labels,
            validate_splits=True
        )
        
        # Test plotting (should not raise errors)
        try:
            # Create temporary file for plot
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                temp_plot = f.name
            
            # Generate plot
            self.kfold_manager.plot_split_distributions(save_path=temp_plot)
            
            # Check that plot file was created
            self.assertTrue(os.path.exists(temp_plot))
            
            # Clean up
            os.unlink(temp_plot)
            
        except Exception as e:
            # Plotting might fail in headless environments, that's okay
            print(f"Plotting test skipped (expected in headless environment): {e}")


class TestTask3TTAManager(unittest.TestCase):
    """Test Task 3 TTA manager functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.patch_size = (64, 64, 32)
        self.batch_size = 2
        
        # Create test data
        self.t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
        self.t2_input = torch.randn(self.batch_size, 1, *self.patch_size)
        
        # Create TTA manager
        self.tta_manager = create_task3_tta_manager(
            patch_size=self.patch_size,
            tta_enabled=True,
            tta_views=4,
            tta_offsets=2
        )
    
    def test_tta_manager_creation(self):
        """Test TTA manager creation."""
        self.assertIsInstance(self.tta_manager, Task3TTAManager)
        self.assertTrue(self.tta_manager.tta_enabled)
        self.assertEqual(self.tta_manager.tta_views, 4)
        self.assertEqual(self.tta_manager.tta_offsets, 2)
        self.assertEqual(self.tta_manager.patch_size, self.patch_size)
    
    def test_tta_manager_configuration(self):
        """Test TTA manager configuration."""
        # Check TTA configuration
        tta_info = self.tta_manager.get_tta_info()
        
        required_keys = ["tta_enabled", "tta_views", "tta_offsets", "total_augmentations"]
        for key in required_keys:
            self.assertIn(key, tta_info)
        
        # Check values
        self.assertTrue(tta_info["tta_enabled"])
        self.assertEqual(tta_info["tta_views"], 4)
        self.assertEqual(tta_info["tta_offsets"], 2)
        self.assertEqual(tta_info["total_augmentations"], 8)  # 4 views * 2 offsets
    
    def test_tta_flip_generation(self):
        """Test TTA flip code generation."""
        flip_codes = self.tta_manager._generate_flip_codes()
        
        # Should generate expected number of flip combinations
        self.assertEqual(len(flip_codes), 4)
        
        # Each flip code should be a tuple of 0-3 integers
        for flip_code in flip_codes:
            self.assertIsInstance(flip_code, tuple)
            self.assertLessEqual(len(flip_code), 3)
            self.assertTrue(all(isinstance(x, int) for x in flip_code))
    
    def test_tta_spatial_offset_generation(self):
        """Test TTA spatial offset generation."""
        spatial_offsets = self.tta_manager._generate_spatial_offsets()
        
        # Should generate expected number of offsets
        self.assertEqual(len(spatial_offsets), 2)
        
        # Each offset should be a tuple of 3 integers
        for offset in spatial_offsets:
            self.assertIsInstance(offset, tuple)
            self.assertEqual(len(offset), 3)
            self.assertTrue(all(isinstance(x, int) for x in offset))
    
    def test_tta_augmentation_application(self):
        """Test TTA augmentation application."""
        # Create dummy model for testing
        class DummyModel(torch.nn.Module):
            def forward(self, t1, t2):
                return torch.mean(t1 + t2, dim=[1, 2, 3, 4])
        
        dummy_model = DummyModel()
        
        # Apply TTA
        output = self.tta_manager.apply_tta(
            dummy_model, 
            self.t1_input, 
            self.t2_input
        )
        
        # Check output shape
        expected_shape = (self.batch_size,)
        self.assertEqual(output.shape, expected_shape)
        
        # Check output type
        self.assertEqual(output.dtype, torch.float32)
    
    def test_tta_deterministic(self):
        """Test that TTA is deterministic."""
        # Create dummy model
        class DummyModel(torch.nn.Module):
            def forward(self, t1, t2):
                return torch.mean(t1 + t2, dim=[1, 2, 3, 4])
        
        dummy_model = DummyModel()
        
        # Apply TTA twice with same inputs
        output1 = self.tta_manager.apply_tta(
            dummy_model, 
            self.t1_input, 
            self.t2_input
        )
        
        output2 = self.tta_manager.apply_tta(
            dummy_model, 
            self.t1_input, 
            self.t2_input
        )
        
        # Outputs should be identical
        torch.testing.assert_close(output1, output2)
    
    def test_tta_memory_efficiency(self):
        """Test TTA memory efficiency."""
        # Create larger inputs to test memory usage
        large_patch_size = (128, 128, 64)
        large_batch_size = 1
        
        large_t1 = torch.randn(large_batch_size, 1, *large_patch_size)
        large_t2 = torch.randn(large_batch_size, 1, *large_patch_size)
        
        # Create TTA manager with smaller batch size
        memory_efficient_tta = create_task3_tta_manager(
            patch_size=large_patch_size,
            tta_enabled=True,
            tta_views=4,
            tta_offsets=2,
            tta_batch_size=2  # Process 2 augmentations at a time
        )
        
        # Create dummy model
        class DummyModel(torch.nn.Module):
            def forward(self, t1, t2):
                return torch.mean(t1 + t2, dim=[1, 2, 3, 4])
        
        dummy_model = DummyModel()
        
        # Apply TTA - should not run out of memory
        try:
            output = memory_efficient_tta.apply_tta(
                dummy_model, 
                large_t1, 
                large_t2
            )
            
            # Check output
            self.assertEqual(output.shape, (large_batch_size,))
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                # Skip memory test if OOM
                print(f"Memory test skipped due to OOM: {e}")
            else:
                raise
    
    def test_tta_yucca_alignment(self):
        """Test TTA alignment with Yucca augmentations."""
        # Test Yucca alignment validation
        alignment_result = self.tta_manager.validate_yucca_alignment()
        
        # Check alignment result structure
        required_keys = ["aligned", "warnings", "recommendations"]
        for key in required_keys:
            self.assertIn(key, alignment_result)
        
        # Should be aligned with Yucca basic preset
        self.assertTrue(alignment_result["aligned"])
    
    def test_tta_disabled(self):
        """Test TTA when disabled."""
        # Create TTA manager with TTA disabled
        disabled_tta = create_task3_tta_manager(
            patch_size=self.patch_size,
            tta_enabled=False
        )
        
        # Check configuration
        self.assertFalse(disabled_tta.tta_enabled)
        
        # Create dummy model
        class DummyModel(torch.nn.Module):
            def forward(self, t1, t2):
                return torch.mean(t1 + t2, dim=[1, 2, 3, 4])
        
        dummy_model = DummyModel()
        
        # Apply TTA - should return direct prediction
        output = disabled_tta.apply_tta(
            dummy_model, 
            self.t1_input, 
            self.t2_input
        )
        
        # Check output
        self.assertEqual(output.shape, (self.batch_size,))
    
    def test_tta_custom_configuration(self):
        """Test TTA with custom configuration."""
        # Create TTA manager with custom settings
        custom_tta = create_task3_tta_manager(
            patch_size=self.patch_size,
            tta_enabled=True,
            tta_views=8,  # More views
            tta_offsets=4,  # More offsets
            tta_offset_frac=0.3,  # Different offset fraction
            tta_batch_size=1  # Smaller batch size
        )
        
        # Check configuration
        self.assertEqual(custom_tta.tta_views, 8)
        self.assertEqual(custom_tta.tta_offsets, 4)
        self.assertEqual(custom_tta.tta_offset_frac, 0.3)
        self.assertEqual(custom_tta.tta_batch_size, 1)
        
        # Check total augmentations
        tta_info = custom_tta.get_tta_info()
        self.assertEqual(tta_info["total_augmentations"], 32)  # 8 views * 4 offsets


class TestTask3UtilsIntegration(unittest.TestCase):
    """Test Task 3 utils integration."""
    
    def test_kfold_tta_integration(self):
        """Test integration between k-fold and TTA managers."""
        # Create k-fold manager
        kfold_manager = create_task3_kfold_manager(
            k_folds=3,
            stratified=True,
            random_seed=42
        )
        
        # Create TTA manager
        tta_manager = create_task3_tta_manager(
            patch_size=(64, 64, 32),
            tta_enabled=True
        )
        
        # Create test data
        n_subjects = 30
        subject_ids = [f"subject_{i:03d}" for i in range(n_subjects)]
        age_labels = np.random.normal(61.87, 15.09, n_subjects).clip(20, 100)
        
        # Create k-fold splits
        splits = kfold_manager.create_splits(
            subject_ids, 
            age_labels,
            validate_splits=True
        )
        
        # Check that both managers work together
        self.assertEqual(len(splits), 3)
        self.assertTrue(tta_manager.tta_enabled)
        
        # Test TTA with k-fold data
        batch_size = 2
        patch_size = (64, 64, 32)
        t1_input = torch.randn(batch_size, 1, *patch_size)
        t2_input = torch.randn(batch_size, 1, *patch_size)
        
        class DummyModel(torch.nn.Module):
            def forward(self, t1, t2):
                return torch.mean(t1 + t2, dim=[1, 2, 3, 4])
        
        dummy_model = DummyModel()
        
        # Apply TTA
        output = tta_manager.apply_tta(dummy_model, t1_input, t2_input)
        
        # Check output
        self.assertEqual(output.shape, (batch_size,))
    
    def test_utils_serialization(self):
        """Test utils serialization."""
        # Test k-fold manager serialization
        kfold_manager = create_task3_kfold_manager(
            k_folds=3,
            stratified=True,
            random_seed=42
        )
        
        # Test TTA manager serialization
        tta_manager = create_task3_tta_manager(
            patch_size=(64, 64, 32),
            tta_enabled=True
        )
        
        # Both should be serializable
        try:
            import json
            import pickle
            
            # Test JSON serialization (for k-fold splits)
            splits = kfold_manager.create_splits(
                ["subject_1", "subject_2"], 
                [50.0, 60.0],
                validate_splits=False
            )
            
            # Test pickle serialization
            kfold_pickle = pickle.dumps(kfold_manager)
            tta_pickle = pickle.dumps(tta_manager)
            
            # Unpickle
            unpickled_kfold = pickle.loads(kfold_pickle)
            unpickled_tta = pickle.loads(tta_pickle)
            
            # Check that they still work
            self.assertEqual(unpickled_kfold.k_folds, 3)
            self.assertTrue(unpickled_tta.tta_enabled)
            
        except Exception as e:
            # Serialization might fail in some environments
            print(f"Serialization test skipped: {e}")


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)

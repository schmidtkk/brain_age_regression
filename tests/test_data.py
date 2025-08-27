"""
Unit Tests for Task 3 Data Module

This module tests the data loading and management functionality for Task 3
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

from task3.data import (
    Task3Dataset,
    Task3DataModule,
    create_task3_dataset,
    create_task3_datamodule
)


class TestTask3Dataset(unittest.TestCase):
    """Test Task 3 dataset functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.patch_size = (64, 64, 32)
        self.n_subjects = 5
        
        # Create test data
        self._create_test_data()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _create_test_data(self):
        """Create test data structure."""
        for i in range(self.n_subjects):
            subject_dir = os.path.join(self.temp_dir, f"subject_{i:03d}")
            os.makedirs(subject_dir, exist_ok=True)
            
            # Create T1 and T2 data
            t1_data = np.random.randn(*self.patch_size).astype(np.float32)
            t2_data = np.random.randn(*self.patch_size).astype(np.float32)
            
            # Save as .npy files
            np.save(os.path.join(subject_dir, "T1.npy"), t1_data)
            np.save(os.path.join(subject_dir, "T2.npy"), t2_data)
            
            # Create label file
            age = np.random.uniform(20, 80)
            with open(os.path.join(subject_dir, "label.txt"), "w") as f:
                f.write(f"{age:.1f}")
    
    def test_dataset_creation(self):
        """Test dataset creation."""
        dataset = create_task3_dataset(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            split="train"
        )
        
        self.assertIsInstance(dataset, Task3Dataset)
        self.assertEqual(len(dataset), self.n_subjects)
    
    def test_dataset_loading(self):
        """Test dataset data loading."""
        dataset = create_task3_dataset(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            split="train"
        )
        
        # Test first sample
        sample = dataset[0]
        
        # Check sample structure
        required_keys = ["t1", "t2", "label", "subject_id", "format"]
        for key in required_keys:
            self.assertIn(key, sample)
        
        # Check data types
        self.assertIsInstance(sample["t1"], torch.Tensor)
        self.assertIsInstance(sample["t2"], torch.Tensor)
        self.assertIsInstance(sample["label"], torch.Tensor)
        self.assertIsInstance(sample["subject_id"], str)
        self.assertIsInstance(sample["format"], str)
        
        # Check shapes
        expected_shape = (1, *self.patch_size)
        self.assertEqual(sample["t1"].shape, expected_shape)
        self.assertEqual(sample["t2"].shape, expected_shape)
        self.assertEqual(sample["label"].shape, (1,))
        
        # Check data ranges
        self.assertTrue(torch.all(sample["t1"] >= -10))
        self.assertTrue(torch.all(sample["t1"] <= 10))
        self.assertTrue(torch.all(sample["t2"] >= -10))
        self.assertTrue(torch.all(sample["t2"] <= 10))
        self.assertTrue(sample["label"].item() >= 20)
        self.assertTrue(sample["label"].item() <= 80)
    
    def test_dataset_format_detection(self):
        """Test automatic format detection."""
        dataset = create_task3_dataset(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            split="train"
        )
        
        # Should detect .npy format
        self.assertEqual(dataset.input_format, "npy")
        
        # All samples should have npy format
        for i in range(len(dataset)):
            sample = dataset[i]
            self.assertEqual(sample["format"], "npy")
    
    def test_dataset_validation(self):
        """Test dataset validation."""
        # Create dataset with invalid data (missing T2)
        invalid_subject_dir = os.path.join(self.temp_dir, "invalid_subject")
        os.makedirs(invalid_subject_dir, exist_ok=True)
        
        # Only T1, no T2
        t1_data = np.random.randn(*self.patch_size).astype(np.float32)
        np.save(os.path.join(invalid_subject_dir, "T1.npy"), t1_data)
        
        # No label file
        
        # Create dataset - should skip invalid subject
        dataset = create_task3_dataset(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            split="train"
        )
        
        # Should only have valid subjects
        self.assertEqual(len(dataset), self.n_subjects)
    
    def test_dataset_statistics(self):
        """Test dataset statistics."""
        dataset = create_task3_dataset(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            split="train"
        )
        
        stats = dataset.get_statistics()
        
        # Check statistics structure
        self.assertIn("total_samples", stats)
        self.assertIn("formats", stats)
        self.assertIn("format_counts", stats)
        
        # Check values
        self.assertEqual(stats["total_samples"], self.n_subjects)
        self.assertEqual(stats["formats"], ["npy"])
        self.assertEqual(stats["format_counts"]["npy"], self.n_subjects)
    
    def test_dataset_sample_info(self):
        """Test sample information retrieval."""
        dataset = create_task3_dataset(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            split="train"
        )
        
        # Get sample info
        sample_info = dataset.get_sample_info(0)
        
        # Check info structure
        required_keys = ["subject_id", "t1_path", "t2_path", "label_path", "format"]
        for key in required_keys:
            self.assertIn(key, sample_info)
        
        # Check paths exist
        self.assertTrue(os.path.exists(sample_info["t1_path"]))
        self.assertTrue(os.path.exists(sample_info["t2_path"]))
        self.assertTrue(os.path.exists(sample_info["label_path"]))
    
    def test_dataset_transforms(self):
        """Test dataset transforms."""
        # Create custom transform
        def custom_transform(data):
            return data * 2.0
        
        dataset = create_task3_dataset(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            split="train",
            transform=custom_transform
        )
        
        # Get sample
        sample = dataset[0]
        
        # Data should be transformed (doubled)
        original_t1 = np.load(os.path.join(self.temp_dir, "subject_000", "T1.npy"))
        expected_t1 = torch.from_numpy(original_t1 * 2.0).float().unsqueeze(0)
        
        torch.testing.assert_close(sample["t1"], expected_t1)


class TestTask3DataModule(unittest.TestCase):
    """Test Task 3 data module functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.patch_size = (64, 64, 32)
        self.batch_size = 2
        self.n_subjects = 10
        
        # Create test data
        self._create_test_data()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _create_test_data(self):
        """Create test data structure."""
        for i in range(self.n_subjects):
            subject_dir = os.path.join(self.temp_dir, f"subject_{i:03d}")
            os.makedirs(subject_dir, exist_ok=True)
            
            # Create T1 and T2 data
            t1_data = np.random.randn(*self.patch_size).astype(np.float32)
            t2_data = np.random.randn(*self.patch_size).astype(np.float32)
            
            # Save as .npy files
            np.save(os.path.join(subject_dir, "T1.npy"), t1_data)
            np.save(os.path.join(subject_dir, "T2.npy"), t2_data)
            
            # Create label file with random age
            age = np.random.uniform(20, 80)
            with open(os.path.join(subject_dir, "label.txt"), "w") as f:
                f.write(f"{age:.1f}")
    
    def test_datamodule_creation(self):
        """Test data module creation."""
        datamodule = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=0
        )
        
        self.assertIsInstance(datamodule, Task3DataModule)
        self.assertEqual(datamodule.batch_size, self.batch_size)
        self.assertEqual(datamodule.k_folds, 5)
        self.assertEqual(datamodule.fold_index, 0)
    
    def test_datamodule_setup(self):
        """Test data module setup."""
        datamodule = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=0
        )
        
        # Setup should work
        datamodule.setup(stage="fit")
        
        # Check that datasets are created
        self.assertIsNotNone(datamodule.train_dataset)
        self.assertIsNotNone(datamodule.val_dataset)
        
        # Check dataset sizes
        self.assertGreater(len(datamodule.train_dataset), 0)
        self.assertGreater(len(datamodule.val_dataset), 0)
        
        # Total should equal n_subjects
        total_samples = len(datamodule.train_dataset) + len(datamodule.val_dataset)
        self.assertEqual(total_samples, self.n_subjects)
    
    def test_datamodule_data_loaders(self):
        """Test data module data loaders."""
        datamodule = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=0
        )
        
        datamodule.setup(stage="fit")
        
        # Test training data loader
        train_loader = datamodule.train_dataloader()
        self.assertIsNotNone(train_loader)
        
        # Test validation data loader
        val_loader = datamodule.val_dataloader()
        self.assertIsNotNone(val_loader)
        
        # Setup for test stage to create test dataset
        datamodule.setup(stage="test")
        
        # Test test data loader
        test_loader = datamodule.test_dataloader()
        self.assertIsNotNone(test_loader)
    
    def test_datamodule_batch_loading(self):
        """Test data module batch loading."""
        datamodule = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=0
        )
        
        datamodule.setup(stage="fit")
        
        # Get training loader
        train_loader = datamodule.train_dataloader()
        
        # Load first batch
        for batch in train_loader:
            # Check batch structure
            required_keys = ["t1", "t2", "label", "subject_id", "format"]
            for key in required_keys:
                self.assertIn(key, batch)
            
            # Check batch shapes
            self.assertEqual(batch["t1"].shape[0], self.batch_size)
            self.assertEqual(batch["t2"].shape[0], self.batch_size)
            self.assertEqual(batch["label"].shape[0], self.batch_size)
            self.assertEqual(len(batch["subject_id"]), self.batch_size)
            self.assertEqual(len(batch["format"]), self.batch_size)
            
            # Check data types
            self.assertIsInstance(batch["t1"], torch.Tensor)
            self.assertIsInstance(batch["t2"], torch.Tensor)
            self.assertIsInstance(batch["label"], torch.Tensor)
            
            # Only test first batch
            break
    
    def test_datamodule_kfold_splitting(self):
        """Test k-fold splitting functionality."""
        datamodule = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=0,
            stratified_splitting=True
        )
        
        datamodule.setup(stage="fit")
        
        # Check that we have both train and validation sets
        self.assertIsNotNone(datamodule.train_dataset)
        self.assertIsNotNone(datamodule.val_dataset)
        
        # Check that datasets are different
        train_indices = set(datamodule.train_dataset.indices)
        val_indices = set(datamodule.val_dataset.indices)
        
        # Should be no overlap
        self.assertEqual(len(train_indices.intersection(val_indices)), 0)
    
    def test_datamodule_different_folds(self):
        """Test different fold indices."""
        # Test fold 0
        datamodule_0 = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=0
        )
        datamodule_0.setup(stage="fit")
        
        # Test fold 1
        datamodule_1 = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=1
        )
        datamodule_1.setup(stage="fit")
        
        # Different folds should have different splits
        train_indices_0 = set(datamodule_0.train_dataset.indices)
        train_indices_1 = set(datamodule_1.train_dataset.indices)
        
        # Should be different (though not guaranteed for small datasets)
        if len(train_indices_0) > 1:  # Only if we have enough samples
            self.assertNotEqual(train_indices_0, train_indices_1)
    
    def test_datamodule_validation(self):
        """Test data module validation."""
        # Test invalid k_folds
        with self.assertRaises(ValueError):
            create_task3_datamodule(
                data_root=self.temp_dir,
                patch_size=self.patch_size,
                batch_size=self.batch_size,
                k_folds=1,  # Invalid
                fold_index=0
            )
        
        # Test invalid fold_index
        with self.assertRaises(ValueError):
            create_task3_datamodule(
                data_root=self.temp_dir,
                patch_size=self.patch_size,
                batch_size=self.batch_size,
                k_folds=5,
                fold_index=5  # Invalid
            )
        
        # Test invalid data root
        with self.assertRaises(FileNotFoundError):
            create_task3_datamodule(
                data_root="/nonexistent/path",
                patch_size=self.patch_size,
                batch_size=self.batch_size,
                k_folds=5,
                fold_index=0
            )
    
    def test_datamodule_info(self):
        """Test data module information retrieval."""
        datamodule = create_task3_datamodule(
            data_root=self.temp_dir,
            patch_size=self.patch_size,
            batch_size=self.batch_size,
            k_folds=5,
            fold_index=0
        )
        
        info = datamodule.get_dataset_info()
        
        # Check info structure
        required_keys = ["data_root", "patch_size", "batch_size", "k_folds", "current_fold"]
        for key in required_keys:
            self.assertIn(key, info)
        
        # Check values
        self.assertEqual(info["data_root"], self.temp_dir)
        self.assertEqual(info["patch_size"], self.patch_size)
        self.assertEqual(info["batch_size"], self.batch_size)
        self.assertEqual(info["k_folds"], 5)
        self.assertEqual(info["current_fold"], 1)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)

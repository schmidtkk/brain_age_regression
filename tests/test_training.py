"""
Unit tests for training.py
"""

import unittest
import tempfile
import os
import torch
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys
sys.path.insert(0, '/home/weidongguo/workspace/fomo2025/baseline-codebase-main')

from task3.training import (
    Task3LightningModule,
    create_kfold_split,
    train_single_fold,
    train_kfold_cv
)


class TestTask3LightningModule(unittest.TestCase):
    """Test cases for Task3LightningModule."""

    def setUp(self):
        """Set up test fixtures."""
        # Use the actual task3 config but disable pretrained weights for testing
        from task3task3_config import TASK3_CONFIG
        self.config = TASK3_CONFIG.copy()
        self.config["use_pretrained_weights"] = False
        self.config["pretrained_ckpt_paths"] = {}

    def test_module_init(self):
        """Test lightning module initialization."""
        module = Task3LightningModule(self.config)

        self.assertIsNotNone(module.model)
        self.assertEqual(module.config["patch_size"], [256, 256, 32])
        self.assertEqual(module.age_mean, 61.87)
        self.assertEqual(module.age_std, 15.09)

    def test_forward_pass(self):
        """Test forward pass."""
        module = Task3LightningModule(self.config)

        t1 = torch.randn(2, 1, 256, 256, 32)
        t2 = torch.randn(2, 1, 256, 256, 32)

        output = module(t1, t2)
        self.assertEqual(output.shape, (2, 1))

    def test_training_step(self):
        """Test training step."""
        module = Task3LightningModule(self.config)

        batch = {
            't1': torch.randn(2, 1, 256, 256, 32),
            't2': torch.randn(2, 1, 256, 256, 32),
            'label': torch.tensor([[65.0], [70.0]], dtype=torch.float32)
        }

        loss = module.training_step(batch, 0)

        self.assertIsInstance(loss, torch.Tensor)
        self.assertGreater(loss.item(), 0)

    def test_validation_step(self):
        """Test validation step."""
        module = Task3LightningModule(self.config)

        batch = {
            't1': torch.randn(2, 1, 256, 256, 32),
            't2': torch.randn(2, 1, 256, 256, 32),
            'label': torch.tensor([[65.0], [70.0]], dtype=torch.float32)
        }

        result = module.validation_step(batch, 0)

        required_keys = ['mae', 'rmse', 'predictions', 'targets']
        for key in required_keys:
            self.assertIn(key, result)

        self.assertEqual(result['predictions'].shape, (2,))
        self.assertEqual(result['targets'].shape, (2,))

    def test_configure_optimizers(self):
        """Test optimizer configuration."""
        module = Task3LightningModule(self.config)

        optim_config = module.configure_optimizers()

        self.assertIn("optimizer", optim_config)
        self.assertIn("lr_scheduler", optim_config)

        self.assertIsInstance(optim_config["optimizer"], torch.optim.Optimizer)
        self.assertEqual(optim_config["lr_scheduler"]["interval"], "epoch")


class TestKFoldSplitting(unittest.TestCase):
    """Test cases for k-fold splitting."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

        # Create mock data directory with subjects
        self.data_dir = Path(self.temp_dir) / "data"
        self.data_dir.mkdir()

        # Create mock subjects with different ages for stratification
        self.subject_ages = []
        for i in range(20):  # 20 subjects
            subject_dir = self.data_dir / f"subject_{i:03d}"
            subject_dir.mkdir()

            # Create mock NPY files
            np.save(subject_dir / "T1.npy", np.random.rand(64, 64, 16).astype(np.float32))
            np.save(subject_dir / "T2.npy", np.random.rand(64, 64, 16).astype(np.float32))

            # Assign different ages for stratification
            age = 50 + (i % 10) * 2  # Ages: 50, 52, 54, ..., 68
            with open(subject_dir / "label.txt", "w") as f:
                f.write(str(age))

            self.subject_ages.append(age)

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_create_kfold_split(self):
        """Test k-fold split creation."""
        folds = create_kfold_split(str(self.data_dir), k_folds=3, random_seed=42)

        self.assertEqual(len(folds), 3)

        # Check that all subjects are accounted for
        all_train_subjects = set()
        all_val_subjects = set()

        for fold in folds:
            train_subjects = fold["train_subjects"]
            val_subjects = fold["val_subjects"]

            # No overlap between train and val
            self.assertEqual(len(set(train_subjects) & set(val_subjects)), 0)

            all_train_subjects.update(train_subjects)
            all_val_subjects.update(val_subjects)

        # All subjects should be used exactly once (each subject in exactly one fold)
        total_subjects = len(self.subject_ages)
        # Check that we have all unique subjects across train and validation sets
        all_subjects = all_train_subjects | all_val_subjects  # Union of sets
        self.assertEqual(len(all_subjects), total_subjects)

    def test_kfold_balance(self):
        """Test that k-fold splits are reasonably balanced."""
        folds = create_kfold_split(str(self.data_dir), k_folds=3, random_seed=42)

        fold_sizes = []
        for fold in folds:
            val_size = len(fold["val_subjects"])
            fold_sizes.append(val_size)

        # Check that fold sizes are reasonably balanced
        min_size = min(fold_sizes)
        max_size = max(fold_sizes)
        avg_size = sum(fold_sizes) / len(fold_sizes)

        # Allow some variation but not too much
        self.assertLess(max_size - min_size, avg_size * 0.5)


class TestTrainingIntegration(unittest.TestCase):
    """Integration tests for training functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

        # Create mock data directory
        self.data_dir = Path(self.temp_dir) / "data"
        self.data_dir.mkdir()

        # Create a few mock subjects
        for i in range(5):
            subject_dir = self.data_dir / f"subject_{i:03d}"
            subject_dir.mkdir()

            np.save(subject_dir / "T1.npy", np.random.rand(64, 64, 16).astype(np.float32))
            np.save(subject_dir / "T2.npy", np.random.rand(64, 64, 16).astype(np.float32))

            age = 60 + i * 2
            with open(subject_dir / "label.txt", "w") as f:
                f.write(str(age))

        # Create output directory
        self.output_dir = Path(self.temp_dir) / "output"
        self.output_dir.mkdir()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)

    @patch('lightning.Trainer')
    def test_train_single_fold(self, mock_trainer_class):
        """Test single fold training."""
        # Create a mock trainer instance
        mock_trainer = MagicMock()
        mock_trainer_class.return_value = mock_trainer
        mock_trainer.fit.return_value = None
        mock_trainer.callback_metrics = {'val/mae': 2.5}

        folds = create_kfold_split(str(self.data_dir), k_folds=5, random_seed=42)

        config = {
            "patch_size": [256, 256, 32],
            "target_spacing": [0.5078, 0.7917, 6.0],
            "age_mean": 61.87,
            "age_std": 15.09,
        }

        fold_result = train_single_fold(
            data_root=str(self.data_dir),
            fold_idx=0,
            fold_split=folds[0],
            output_dir=str(self.output_dir),
            config=config
        )

        # Check that result contains expected keys
        required_keys = ["fold_idx", "best_val_mae", "best_val_rmse", "checkpoint_path"]
        for key in required_keys:
            self.assertIn(key, fold_result)

        self.assertEqual(fold_result["fold_idx"], 0)

    @patch('task3.training.train_single_fold')
    def test_train_kfold_cv(self, mock_train_single_fold):
        """Test k-fold cross-validation training."""
        # Mock single fold training
        mock_train_single_fold.return_value = {
            "fold_idx": 0,
            "best_val_mae": 2.5,
            "best_val_rmse": 3.1,
            "checkpoint_path": "/path/to/checkpoint.ckpt"
        }

        cv_results = train_kfold_cv(
            data_root=str(self.data_dir),
            output_dir=str(self.output_dir),
            k_folds=3,  # Smaller number for faster testing
            random_seed=42
        )

        # Check that results contain expected keys
        required_keys = ["fold_results", "mean_mae", "std_mae", "mean_rmse", "std_rmse", "k_folds"]
        for key in required_keys:
            self.assertIn(key, cv_results)

        self.assertEqual(cv_results["k_folds"], 3)
        self.assertEqual(len(cv_results["fold_results"]), 3)

        # Check that results file was created
        results_file = self.output_dir / "cv_results.json"
        self.assertTrue(results_file.exists())


class TestTrainingEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions."""

    def test_empty_data_directory(self):
        """Test handling of empty data directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            empty_dir = Path(temp_dir) / "empty"
            empty_dir.mkdir()

            with self.assertRaises(ValueError):
                create_kfold_split(str(empty_dir), k_folds=5)

    def test_insufficient_subjects(self):
        """Test handling when there are fewer subjects than folds."""
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            data_dir.mkdir()

            # Create only 2 subjects
            for i in range(2):
                subject_dir = data_dir / f"subject_{i:03d}"
                subject_dir.mkdir()

                np.save(subject_dir / "T1.npy", np.random.rand(64, 64, 16).astype(np.float32))
                np.save(subject_dir / "T2.npy", np.random.rand(64, 64, 16).astype(np.float32))

                with open(subject_dir / "label.txt", "w") as f:
                    f.write("65.5")

            # This should work but reduce folds to match available subjects
            folds = create_kfold_split(str(data_dir), k_folds=5, random_seed=42)
            self.assertEqual(len(folds), 2)  # Should reduce to number of subjects

    def test_module_with_custom_config(self):
        """Test lightning module with custom configuration."""
        custom_config = {
            "patch_size": [128, 128, 16],
            "target_spacing": [0.5, 0.5, 6.0],
            "age_mean": 60.0,
            "age_std": 10.0,
            "learning_rate": 1e-3,
        }

        module = Task3LightningModule(custom_config)

        self.assertEqual(module.config["patch_size"], [128, 128, 16])
        self.assertEqual(module.age_mean, 60.0)
        self.assertEqual(module.age_std, 10.0)


class TestTrainingUtilities(unittest.TestCase):
    """Test training utility functions."""

    def test_setup_experiment_dir(self):
        """Test experiment directory setup."""
        from task3.training import setup_experiment_dir

        with tempfile.TemporaryDirectory() as temp_dir:
            exp_dir = setup_experiment_dir("test_experiment", temp_dir)

            self.assertTrue(exp_dir.exists())
            self.assertTrue(exp_dir.is_dir())
            self.assertIn("test_experiment", str(exp_dir))

    def test_save_training_config(self):
        """Test training configuration saving."""
        from task3.training import save_training_config

        config = {"learning_rate": 1e-4, "batch_size": 2}

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "output"
            output_dir.mkdir()

            save_training_config(config, output_dir)

            config_file = output_dir / "config.json"
            self.assertTrue(config_file.exists())

            # Check content
            import json
            with open(config_file, 'r') as f:
                saved_config = json.load(f)

            self.assertEqual(saved_config["learning_rate"], 1e-4)
            self.assertEqual(saved_config["batch_size"], 2)


if __name__ == '__main__':
    unittest.main()

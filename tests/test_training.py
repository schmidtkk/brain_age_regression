"""
Unit Tests for Task 3 Training Module

This module tests the training pipeline functionality for Task 3
(Brain Age Regression).
"""

import unittest
import tempfile
import os
import torch
import numpy as np
from pathlib import Path

# Add project root to path
import sys
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from task3.training import (
    Task3Trainer,
    create_task3_trainer,
    create_task3_callbacks,
    create_task3_logger
)
from task3.config import get_task3_config, get_task3_hyperparams


class TestTask3Trainer(unittest.TestCase):
    """Test Task 3 trainer functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = get_task3_config()
        self.hyperparams = get_task3_hyperparams()
        self.fold_index = 0
        
        # Create trainer
        self.trainer = create_task3_trainer(
            fold_index=self.fold_index,
            config=self.config
        )
    
    def test_trainer_creation(self):
        """Test trainer creation."""
        self.assertIsInstance(self.trainer, Task3Trainer)
        self.assertEqual(self.trainer.fold_index, self.fold_index)
        self.assertIsNotNone(self.trainer.model)
        self.assertIsNotNone(self.trainer.tta_manager)
    
    def test_trainer_configuration(self):
        """Test trainer configuration."""
        # Check that configuration is loaded
        self.assertIsNotNone(self.trainer.config)
        self.assertIsNotNone(self.trainer.hyperparams)
        
        # Check key configuration values
        self.assertEqual(self.trainer.config["task_name"], "Task003_FOMO3")
        self.assertEqual(self.trainer.config["modalities"], ("T1", "T2"))
        self.assertTrue(self.trainer.config["tta_enabled"])
    
    def test_trainer_model(self):
        """Test trainer model."""
        # Check model type
        self.assertIsNotNone(self.trainer.model)
        
        # Check model parameters
        total_params = sum(p.numel() for p in self.trainer.model.parameters())
        self.assertGreater(total_params, 80_000_000)  # At least 80M parameters
        
        # Check model is in training mode
        self.assertTrue(self.trainer.model.training)
    
    def test_trainer_tta_manager(self):
        """Test trainer TTA manager."""
        # Check TTA manager
        self.assertIsNotNone(self.trainer.tta_manager)
        self.assertTrue(self.trainer.tta_manager.tta_enabled)
        
        # Check TTA configuration
        tta_info = self.trainer.tta_manager.get_tta_info()
        self.assertIn("tta_enabled", tta_info)
        self.assertTrue(tta_info["tta_enabled"])
    
    def test_trainer_metrics(self):
        """Test trainer metrics initialization."""
        # Check that metrics are initialized
        self.assertIsNotNone(self.trainer.train_mae)
        self.assertIsNotNone(self.trainer.train_mse)
        self.assertIsNotNone(self.trainer.val_mae)
        self.assertIsNotNone(self.trainer.val_mse)
        
        # Check metric types
        self.assertIsInstance(self.trainer.train_mae, torch.nn.Module)
        self.assertIsInstance(self.trainer.train_mse, torch.nn.Module)
        self.assertIsInstance(self.trainer.val_mae, torch.nn.Module)
        self.assertIsInstance(self.trainer.val_mse, torch.nn.Module)
    
    def test_trainer_age_normalization(self):
        """Test trainer age normalization."""
        # Check age normalization parameters
        self.assertEqual(self.trainer.age_mean, 61.87)
        self.assertEqual(self.trainer.age_std, 15.09)
        self.assertTrue(self.trainer.age_normalization)
    
    def test_trainer_forward_pass(self):
        """Test trainer forward pass."""
        # Create test inputs
        batch_size = 2
        patch_size = [64, 64, 32]  # Small size for testing
        
        t1_input = torch.randn(batch_size, 1, *patch_size)
        t2_input = torch.randn(batch_size, 1, *patch_size)
        
        # Test forward pass
        with torch.no_grad():
            output = self.trainer.forward(t1_input, t2_input)
        
        # Check output
        self.assertEqual(output.shape, (batch_size,))
        self.assertEqual(output.dtype, torch.float32)
    
    def test_trainer_training_step(self):
        """Test trainer training step."""
        # Create test batch
        batch_size = 2
        patch_size = [64, 64, 32]
        
        batch = {
            "t1": torch.randn(batch_size, 1, *patch_size),
            "t2": torch.randn(batch_size, 1, *patch_size),
            "label": torch.randn(batch_size, 1) * 15.09 + 61.87  # Normalized ages
        }
        
        # Test training step
        result = self.trainer.training_step(batch, batch_idx=0)
        
        # Check result structure
        required_keys = ["loss", "mae", "mse", "predictions", "targets"]
        for key in required_keys:
            self.assertIn(key, result)
        
        # Check result types
        self.assertIsInstance(result["loss"], torch.Tensor)
        self.assertIsInstance(result["mae"], torch.Tensor)
        self.assertIsInstance(result["mse"], torch.Tensor)
        self.assertIsInstance(result["predictions"], torch.Tensor)
        self.assertIsInstance(result["targets"], torch.Tensor)
        
        # Check shapes
        self.assertEqual(result["predictions"].shape, (batch_size,))
        self.assertEqual(result["targets"].shape, (batch_size,))
        
        # Check that loss is scalar
        self.assertEqual(result["loss"].dim(), 0)
    
    def test_trainer_validation_step(self):
        """Test trainer validation step."""
        # Create test batch
        batch_size = 2
        patch_size = [64, 64, 32]
        
        batch = {
            "t1": torch.randn(batch_size, 1, *patch_size),
            "t2": torch.randn(batch_size, 1, *patch_size),
            "label": torch.randn(batch_size, 1) * 15.09 + 61.87  # Normalized ages
        }
        
        # Test validation step
        result = self.trainer.validation_step(batch, batch_idx=0)
        
        # Check result structure
        required_keys = ["mae", "mse", "predictions", "targets"]
        for key in required_keys:
            self.assertIn(key, result)
        
        # Check result types
        self.assertIsInstance(result["mae"], torch.Tensor)
        self.assertIsInstance(result["mse"], torch.Tensor)
        self.assertIsInstance(result["predictions"], torch.Tensor)
        self.assertIsInstance(result["targets"], torch.Tensor)
        
        # Check shapes
        self.assertEqual(result["predictions"].shape, (batch_size,))
        self.assertEqual(result["targets"].shape, (batch_size,))
    
    def test_trainer_optimizer_configuration(self):
        """Test trainer optimizer configuration."""
        # Get optimizers
        optimizers = self.trainer.configure_optimizers()
        
        # Check structure
        self.assertIn("optimizer", optimizers)
        self.assertIn("lr_scheduler", optimizers)
        
        # Check optimizer
        optimizer = optimizers["optimizer"]
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        
        # Check learning rate
        expected_lr = self.hyperparams["TRAINING_HYPERPARAMS"]["learning_rate"]
        self.assertEqual(optimizer.param_groups[0]["lr"], expected_lr)
        
        # Check weight decay
        expected_wd = self.hyperparams["TRAINING_HYPERPARAMS"]["weight_decay"]
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], expected_wd)
        
        # Check scheduler
        scheduler_config = optimizers["lr_scheduler"]
        self.assertIn("scheduler", scheduler_config)
        self.assertIn("monitor", scheduler_config)
        self.assertIn("frequency", scheduler_config)
        
        scheduler = scheduler_config["scheduler"]
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    
    def test_trainer_callbacks(self):
        """Test trainer callback creation."""
        # Create callbacks
        callbacks = create_task3_callbacks(self.config)
        
        # Check that callbacks are created
        self.assertIsInstance(callbacks, list)
        self.assertGreater(len(callbacks), 0)
        
        # Check callback types
        from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
        
        callback_types = [type(callback) for callback in callbacks]
        self.assertIn(ModelCheckpoint, callback_types)
        self.assertIn(EarlyStopping, callback_types)
        self.assertIn(LearningRateMonitor, callback_types)
    
    def test_trainer_logger(self):
        """Test trainer logger creation."""
        # Create logger
        logger = create_task3_logger(self.config, self.fold_index)
        
        # Check logger type
        from lightning.pytorch.loggers import TensorBoardLogger
        self.assertIsInstance(logger, TensorBoardLogger)
        
        # Check logger name
        expected_name = f"task3_fold_{self.fold_index + 1}"
        self.assertEqual(logger.name, expected_name)
    
    def test_trainer_lifecycle_hooks(self):
        """Test trainer lifecycle hooks."""
        # Mock the trainer attribute to avoid RuntimeError
        from unittest.mock import MagicMock
        mock_trainer = MagicMock()
        mock_trainer.callback_metrics = {"val/mae": torch.tensor(2.5)}
        self.trainer.trainer = mock_trainer
        
        # Test on_train_start
        self.trainer.on_train_start()
        
        # Test on_train_end
        self.trainer.on_train_end()
        
        # Test on_validation_start
        self.trainer.on_validation_start()
        
        # Test on_validation_end
        self.trainer.on_validation_end()
        
        # These methods should not raise errors
        # They mainly print information and log metrics
    
    def test_trainer_device_handling(self):
        """Test trainer device handling."""
        if torch.cuda.is_available():
            # Move trainer to CUDA
            self.trainer = self.trainer.cuda()
            
            # Check that model is on CUDA
            self.assertEqual(next(self.trainer.model.parameters()).device.type, "cuda")
            
            # Move back to CPU
            self.trainer = self.trainer.cpu()
            
            # Check that model is on CPU
            self.assertEqual(next(self.trainer.model.parameters()).device.type, "cpu")
    
    def test_trainer_save_load(self):
        """Test trainer save and load functionality."""
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.ckpt', delete=False) as f:
            temp_file = f.name
        
        try:
            # Save trainer state
            torch.save(self.trainer.state_dict(), temp_file)
            
            # Check file exists
            self.assertTrue(os.path.exists(temp_file))
            
            # Create new trainer
            new_trainer = create_task3_trainer(
                fold_index=self.fold_index,
                config=self.config
            )
            
            # Load state
            new_trainer.load_state_dict(torch.load(temp_file))
            
            # Check that configurations match
            self.assertEqual(new_trainer.fold_index, self.trainer.fold_index)
            self.assertEqual(new_trainer.age_mean, self.trainer.age_mean)
            self.assertEqual(new_trainer.age_std, self.trainer.age_std)
            
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.unlink(temp_file)


class TestTask3TrainerFactory(unittest.TestCase):
    """Test Task 3 trainer factory functions."""
    
    def test_create_task3_trainer(self):
        """Test trainer factory function."""
        trainer = create_task3_trainer(fold_index=0)
        
        # Check trainer type
        self.assertIsInstance(trainer, Task3Trainer)
        
        # Check default configuration
        self.assertEqual(trainer.fold_index, 0)
        self.assertIsNotNone(trainer.config)
        self.assertIsNotNone(trainer.hyperparams)
    
    def test_create_task3_trainer_custom_config(self):
        """Test trainer factory function with custom config."""
        custom_config = {
            "task_name": "Custom_Task",
            "tta_enabled": False,
            "age_mean": 50.0,
            "age_std": 10.0
        }
        
        trainer = create_task3_trainer(
            fold_index=1,
            config=custom_config
        )
        
        # Check custom configuration
        self.assertEqual(trainer.fold_index, 1)
        self.assertEqual(trainer.config["task_name"], "Custom_Task")
        self.assertFalse(trainer.config["tta_enabled"])
        self.assertEqual(trainer.age_mean, 50.0)
        self.assertEqual(trainer.age_std, 10.0)
    
    def test_create_task3_callbacks(self):
        """Test callbacks factory function."""
        callbacks = create_task3_callbacks()
        
        # Check callbacks
        self.assertIsInstance(callbacks, list)
        self.assertGreater(len(callbacks), 0)
        
        # Check callback types
        from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
        
        callback_types = [type(callback) for callback in callbacks]
        self.assertIn(ModelCheckpoint, callback_types)
        self.assertIn(EarlyStopping, callback_types)
        self.assertIn(LearningRateMonitor, callback_types)
    
    def test_create_task3_logger(self):
        """Test logger factory function."""
        logger = create_task3_logger(fold_index=2)
        
        # Check logger type
        from lightning.pytorch.loggers import TensorBoardLogger
        self.assertIsInstance(logger, TensorBoardLogger)
        
        # Check logger name
        expected_name = "task3_fold_3"
        self.assertEqual(logger.name, expected_name)


class TestTask3TrainerIntegration(unittest.TestCase):
    """Test Task 3 trainer integration."""
    
    def test_trainer_full_pipeline(self):
        """Test full training pipeline setup."""
        # Create trainer
        trainer = create_task3_trainer(fold_index=0)
        
        # Create callbacks
        callbacks = create_task3_callbacks()
        
        # Create logger
        logger = create_task3_logger(fold_index=0)
        
        # Check that all components work together
        self.assertIsInstance(trainer, Task3Trainer)
        self.assertIsInstance(callbacks, list)
        self.assertIsNotNone(logger)  # Simplified check - just ensure logger exists
        
        # Check that trainer can be configured
        optimizers = trainer.configure_optimizers()
        self.assertIn("optimizer", optimizers)
        self.assertIn("lr_scheduler", optimizers)
    
    def test_trainer_hyperparameter_consistency(self):
        """Test trainer hyperparameter consistency."""
        trainer = create_task3_trainer(fold_index=0)
        
        # Get hyperparameters
        hyperparams = get_task3_hyperparams()
        
        # Check that trainer uses correct hyperparameters
        optimizer = trainer.configure_optimizers()["optimizer"]
        expected_lr = hyperparams["TRAINING_HYPERPARAMS"]["learning_rate"]
        expected_wd = hyperparams["TRAINING_HYPERPARAMS"]["weight_decay"]
        
        self.assertEqual(optimizer.param_groups[0]["lr"], expected_lr)
        self.assertEqual(optimizer.param_groups[0]["weight_decay"], expected_wd)
    
    def test_trainer_config_override(self):
        """Test trainer configuration override."""
        # Create custom config
        custom_config = {
            "tta_enabled": False,
            "age_normalization": False,
            "checkpoint_dir": "/custom/checkpoints",
            "early_stopping": False
        }
        
        # Create trainer with custom config
        trainer = create_task3_trainer(
            fold_index=0,
            config=custom_config
        )
        
        # Check that custom config is applied
        self.assertFalse(trainer.config["tta_enabled"])
        self.assertFalse(trainer.age_normalization)
        self.assertEqual(trainer.config["checkpoint_dir"], "/custom/checkpoints")
        self.assertFalse(trainer.config["early_stopping"])
        
        # Check that TTA is disabled
        self.assertFalse(trainer.tta_manager.tta_enabled)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)

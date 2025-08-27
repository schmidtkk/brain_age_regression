"""
Unit Tests for Task 3 Configuration Module

This module tests the configuration validation and hyperparameter management
for Task 3 (Brain Age Regression).
"""

import unittest
import tempfile
import os
import json
from pathlib import Path

# Add project root to path
import sys
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from task3.config import (
    get_task3_config,
    get_task3_hyperparams,
    validate_task3_config,
    validate_hyperparameters
)


class TestTask3Config(unittest.TestCase):
    """Test Task 3 configuration functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = get_task3_config()
        self.hyperparams = get_task3_hyperparams()
    
    def test_config_structure(self):
        """Test that configuration has required structure."""
        required_keys = [
            "task_name", "task_type", "modalities", "model_architecture",
            "fusion_type", "patch_size", "target_spacing", "age_normalization",
            "age_mean", "age_std", "k_folds", "tta_enabled"
        ]
        
        for key in required_keys:
            self.assertIn(key, self.config, f"Missing required key: {key}")
    
    def test_config_values(self):
        """Test that configuration values are correct."""
        # Task-specific values
        self.assertEqual(self.config["task_name"], "Task003_FOMO3")
        self.assertEqual(self.config["task_type"], "regression")
        self.assertEqual(self.config["modalities"], ("T1", "T2"))
        self.assertEqual(self.config["model_architecture"], "unet_xl")
        self.assertEqual(self.config["fusion_type"], "attention")
        
        # Patch size and spacing
        self.assertEqual(self.config["patch_size"], [256, 256, 32])
        self.assertEqual(self.config["target_spacing"], [0.5078, 0.7917, 6.0000])
        
        # Age normalization
        self.assertTrue(self.config["age_normalization"])
        self.assertEqual(self.config["age_mean"], 61.87)
        self.assertEqual(self.config["age_std"], 15.09)
        
        # K-fold and TTA
        self.assertEqual(self.config["k_folds"], 5)
        self.assertTrue(self.config["tta_enabled"])
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config should pass
        is_valid, errors = validate_task3_config(self.config)
        self.assertTrue(is_valid, f"Config validation failed: {errors}")
        self.assertEqual(len(errors), 0)
    
    def test_config_validation_failures(self):
        """Test configuration validation failures."""
        # Test missing required key
        invalid_config = self.config.copy()
        del invalid_config["task_name"]
        
        is_valid, errors = validate_task3_config(invalid_config)
        self.assertFalse(is_valid)
        self.assertIn("task_name", str(errors))
        
        # Test invalid task type
        invalid_config = self.config.copy()
        invalid_config["task_type"] = "invalid_type"
        
        is_valid, errors = validate_task3_config(invalid_config)
        self.assertFalse(is_valid)
        self.assertIn("Task 3 must be regression task", str(errors))
        
        # Test invalid modalities
        invalid_config = self.config.copy()
        invalid_config["modalities"] = ("T1",)  # Missing T2
        
        is_valid, errors = validate_task3_config(invalid_config)
        self.assertFalse(is_valid)
        self.assertIn("modalities", str(errors))
    
    def test_config_immutability(self):
        """Test that configuration is not accidentally modified."""
        original_config = get_task3_config()
        original_patch_size = original_config["patch_size"].copy()
        
        # Modify the returned config
        original_config["patch_size"][0] = 999
        
        # Get fresh config
        fresh_config = get_task3_config()
        
        # Original should be unchanged
        self.assertEqual(original_config["patch_size"][0], 999)
        # Fresh config should have original values
        self.assertEqual(fresh_config["patch_size"][0], 256)


class TestTask3Hyperparams(unittest.TestCase):
    """Test Task 3 hyperparameters functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.hyperparams = get_task3_hyperparams()
    
    def test_hyperparams_structure(self):
        """Test that hyperparameters have required structure."""
        required_categories = [
            "MODEL_HYPERPARAMS", "TRAINING_HYPERPARAMS", "DATA_HYPERPARAMS",
            "VALIDATION_HYPERPARAMS", "LOSS_HYPERPARAMS", "CHECKPOINT_HYPERPARAMS",
            "HARDWARE_HYPERPARAMS", "LOGGING_HYPERPARAMS"
        ]
        
        for category in required_categories:
            self.assertIn(category, self.hyperparams, f"Missing category: {category}")
    
    def test_model_hyperparams(self):
        """Test model hyperparameters."""
        model_params = self.hyperparams["MODEL_HYPERPARAMS"]
        
        # Check UNet-XL parameters
        self.assertIn("unet_xl", model_params)
        unet_params = model_params["unet_xl"]
        
        required_unet_keys = ["starting_filters", "max_filters", "depth"]
        for key in required_unet_keys:
            self.assertIn(key, unet_params, f"Missing UNet parameter: {key}")
        
        # Check fusion parameters
        self.assertIn("attention_fusion", model_params)
        fusion_params = model_params["attention_fusion"]
        
        required_fusion_keys = ["attention_heads", "attention_type"]
        for key in required_fusion_keys:
            self.assertIn(key, fusion_params, f"Missing fusion parameter: {key}")
    
    def test_training_hyperparams(self):
        """Test training hyperparameters."""
        training_params = self.hyperparams["TRAINING_HYPERPARAMS"]
        
        required_keys = ["epochs", "batch_size", "learning_rate", "weight_decay"]
        for key in required_keys:
            self.assertIn(key, training_params, f"Missing training parameter: {key}")
        
        # Check phase-based learning rates
        self.assertIn("phase1_head_lr", training_params)
        self.assertIn("phase2_head_lr", training_params)
        self.assertIn("phase2_encoder_lr", training_params)
    
    def test_validation_hyperparams(self):
        """Test validation hyperparameters."""
        validation_params = self.hyperparams["VALIDATION_HYPERPARAMS"]
        
        required_keys = ["k_folds", "stratified_splitting", "tta_enabled"]
        for key in required_keys:
            self.assertIn(key, validation_params, f"Missing validation parameter: {key}")
        
        # Check TTA parameters
        self.assertTrue(validation_params["tta_enabled"])
        self.assertEqual(validation_params["tta_views"], 4)
        self.assertEqual(validation_params["tta_offsets"], 2)
    
    def test_hyperparams_validation(self):
        """Test hyperparameters validation."""
        # Valid hyperparams should pass
        is_valid, errors = validate_hyperparameters(self.hyperparams)
        self.assertTrue(is_valid, f"Hyperparams validation failed: {errors}")
        self.assertEqual(len(errors), 0)
    
    def test_hyperparams_validation_failures(self):
        """Test hyperparameters validation failures."""
        # Test missing category
        invalid_hyperparams = self.hyperparams.copy()
        del invalid_hyperparams["MODEL_HYPERPARAMS"]
        
        is_valid, errors = validate_hyperparameters(invalid_hyperparams)
        self.assertFalse(is_valid)
        self.assertIn("MODEL_HYPERPARAMS", str(errors))
        
        # Test invalid model parameters
        invalid_hyperparams = self.hyperparams.copy()
        invalid_hyperparams["MODEL_HYPERPARAMS"]["unet_xl"]["starting_filters"] = -1
        
        is_valid, errors = validate_hyperparameters(invalid_hyperparams)
        self.assertFalse(is_valid)
        self.assertIn("Starting filters must be positive", str(errors))


class TestTask3ConfigIntegration(unittest.TestCase):
    """Test Task 3 configuration integration."""
    
    def test_config_hyperparams_consistency(self):
        """Test that config and hyperparams are consistent."""
        config = get_task3_config()
        hyperparams = get_task3_hyperparams()
        
        # Check patch size consistency
        config_patch_size = config["patch_size"]
        hyperparams_patch_size = hyperparams["DATA_HYPERPARAMS"]["patch_size"]
        self.assertEqual(config_patch_size, hyperparams_patch_size)
        
        # Check k-fold consistency
        config_k_folds = config["k_folds"]
        hyperparams_k_folds = hyperparams["VALIDATION_HYPERPARAMS"]["k_folds"]
        self.assertEqual(config_k_folds, hyperparams_k_folds)
        
        # Check TTA consistency
        config_tta_enabled = config["tta_enabled"]
        hyperparams_tta_enabled = hyperparams["VALIDATION_HYPERPARAMS"]["tta_enabled"]
        self.assertEqual(config_tta_enabled, hyperparams_tta_enabled)
    
    def test_config_serialization(self):
        """Test that configuration can be serialized to JSON."""
        config = get_task3_config()
        hyperparams = get_task3_hyperparams()
        
        # Test config serialization
        try:
            config_json = json.dumps(config, default=str)
            self.assertIsInstance(config_json, str)
        except Exception as e:
            self.fail(f"Config serialization failed: {e}")
        
        # Test hyperparams serialization
        try:
            hyperparams_json = json.dumps(hyperparams, default=str)
            self.assertIsInstance(hyperparams_json, str)
        except Exception as e:
            self.fail(f"Hyperparams serialization failed: {e}")
    
    def test_config_file_operations(self):
        """Test configuration file operations."""
        config = get_task3_config()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config, f, indent=2)
            temp_file = f.name
        
        try:
            # Read back the config
            with open(temp_file, 'r') as f:
                loaded_config = json.load(f)
            
            # Check that key values are preserved
            self.assertEqual(loaded_config["task_name"], config["task_name"])
            self.assertEqual(loaded_config["patch_size"], config["patch_size"])
            self.assertEqual(loaded_config["age_mean"], config["age_mean"])
            
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.unlink(temp_file)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)

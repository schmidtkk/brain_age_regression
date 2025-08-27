"""
Unit Tests for Task 3 Models Module

This module tests the hard-coded fusion model architecture for Task 3
(Brain Age Regression).
"""

import unittest
import torch
import tempfile
import os
from pathlib import Path

# Add project root to path
import sys
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from task3.models import (
    Task3FusionModel,
    create_task3_fusion_model
)


class TestTask3FusionModel(unittest.TestCase):
    """Test Task 3 fusion model functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.patch_size = [64, 64, 32]  # Small size for testing
        self.batch_size = 2
        self.model = create_task3_fusion_model()
    
    def test_model_creation(self):
        """Test that model can be created successfully."""
        self.assertIsInstance(self.model, Task3FusionModel)
        self.assertIsInstance(self.model, torch.nn.Module)
    
    def test_model_architecture(self):
        """Test model architecture components."""
        # Check that all required components exist
        self.assertIsNotNone(self.model.t1_encoder)
        self.assertIsNotNone(self.model.t2_encoder)
        self.assertIsNotNone(self.model.fusion)
        self.assertIsNotNone(self.model.regression_head)
        
        # Check component types
        self.assertIsInstance(self.model.t1_encoder, torch.nn.Module)
        self.assertIsInstance(self.model.t2_encoder, torch.nn.Module)
        self.assertIsInstance(self.model.fusion, torch.nn.Module)
        self.assertIsInstance(self.model.regression_head, torch.nn.Module)
    
    def test_model_parameters(self):
        """Test model parameter count and trainability."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        # All parameters should be trainable
        self.assertEqual(total_params, trainable_params)
        
        # Parameter count should be reasonable (around 87M)
        self.assertGreater(total_params, 80_000_000)  # At least 80M
        self.assertLess(total_params, 100_000_000)    # Less than 100M
    
    def test_model_configuration(self):
        """Test model configuration attributes."""
        # Check patch size
        self.assertEqual(self.model.patch_size, [256, 256, 32])
        
        # Check modalities
        self.assertEqual(self.model.num_modalities, 2)
        
        # Check age normalization
        self.assertTrue(self.model.age_normalization)
        self.assertEqual(self.model.age_mean, 61.87)
        self.assertEqual(self.model.age_std, 15.09)
    
    def test_forward_pass(self):
        """Test model forward pass with valid inputs."""
        # Create test inputs
        t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
        t2_input = torch.randn(self.batch_size, 1, *self.patch_size)
        
        # Forward pass
        with torch.no_grad():
            output = self.model(t1_input, t2_input)
        
        # Check output shape
        expected_shape = (self.batch_size,)
        self.assertEqual(output.shape, expected_shape)
        
        # Check output type
        self.assertEqual(output.dtype, torch.float32)
        
        # Check output range (should be reasonable age values)
        self.assertTrue(torch.all(output >= 0))  # Ages should be positive
        self.assertTrue(torch.all(output <= 150))  # Ages should be reasonable
    
    def test_forward_pass_different_patch_sizes(self):
        """Test model forward pass with different patch sizes."""
        # Test with smaller patch size
        small_patch_size = [32, 32, 16]
        t1_input = torch.randn(self.batch_size, 1, *small_patch_size)
        t2_input = torch.randn(self.batch_size, 1, *small_patch_size)
        
        with torch.no_grad():
            output = self.model(t1_input, t2_input)
        
        # Check output shape
        expected_shape = (self.batch_size,)
        self.assertEqual(output.shape, expected_shape)
    
    def test_input_validation(self):
        """Test model input validation."""
        # Test mismatched batch sizes
        t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
        t2_input = torch.randn(self.batch_size + 1, 1, *self.patch_size)
        
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(t1_input, t2_input)
        
        # Test mismatched spatial dimensions
        t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
        t2_input = torch.randn(self.batch_size, 1, 64, 64, 16)  # Different spatial size
        
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(t1_input, t2_input)
        
        # Test wrong channel dimension
        t1_input = torch.randn(self.batch_size, 2, *self.patch_size)  # Wrong channels
        t2_input = torch.randn(self.batch_size, 1, *self.patch_size)
        
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(t1_input, t2_input)
    
    def test_age_normalization(self):
        """Test age normalization and denormalization."""
        # Create test inputs
        t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
        t2_input = torch.randn(self.batch_size, 1, *self.patch_size)
        
        # Test with age normalization enabled
        self.model.age_normalization = True
        
        with torch.no_grad():
            output = self.model(t1_input, t2_input)
        
        # Output should be denormalized (real age values)
        self.assertTrue(torch.all(output >= 0))
        self.assertTrue(torch.all(output <= 150))
        
        # Test with age normalization disabled
        self.model.age_normalization = False
        
        with torch.no_grad():
            output = self.model(t1_input, t2_input)
        
        # Output should be normalized (around 0)
        self.assertTrue(torch.all(output >= -10))
        self.assertTrue(torch.all(output <= 10))
    
    def test_model_device_movement(self):
        """Test model movement to different devices."""
        if torch.cuda.is_available():
            # Move to CUDA
            self.model = self.model.cuda()
            
            # Create CUDA inputs
            t1_input = torch.randn(self.batch_size, 1, *self.patch_size, device='cuda')
            t2_input = torch.randn(self.batch_size, 1, *self.patch_size, device='cuda')
            
            # Forward pass on CUDA
            with torch.no_grad():
                output = self.model(t1_input, t2_input)
            
            # Check output device
            self.assertEqual(output.device.type, 'cuda')
            
            # Move back to CPU
            self.model = self.model.cpu()
            
            # Create CPU inputs
            t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
            t2_input = torch.randn(self.batch_size, 1, *self.patch_size)
            
            # Forward pass on CPU
            with torch.no_grad():
                output = self.model(t1_input, t2_input)
            
            # Check output device
            self.assertEqual(output.device.type, 'cpu')
    
    def test_model_save_load(self):
        """Test model saving and loading."""
        # Create test inputs
        t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
        t2_input = torch.randn(self.batch_size, 1, *self.patch_size)
        
        # Set model to eval mode to ensure deterministic behavior
        self.model.eval()
        
        # Get original output
        with torch.no_grad():
            original_output = self.model(t1_input, t2_input)
        
        # Save model
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
            torch.save(self.model.state_dict(), f.name)
            temp_file = f.name
        
        try:
            # Create new model
            new_model = create_task3_fusion_model()
            new_model.eval()  # Set to eval mode for deterministic behavior
            
            # Load state dict
            new_model.load_state_dict(torch.load(temp_file))
            
            # Get new output
            with torch.no_grad():
                new_output = new_model(t1_input, t2_input)
            
            # Outputs should be identical
            torch.testing.assert_close(original_output, new_output)
            
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.unlink(temp_file)
    
    def test_model_gradient_flow(self):
        """Test that gradients flow through the model."""
        # Create test inputs
        t1_input = torch.randn(self.batch_size, 1, *self.patch_size, requires_grad=True)
        t2_input = torch.randn(self.batch_size, 1, *self.patch_size, requires_grad=True)
        
        # Forward pass
        output = self.model(t1_input, t2_input)
        
        # Create dummy loss
        target = torch.randn_like(output)
        loss = torch.nn.functional.mse_loss(output, target)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        self.assertIsNotNone(t1_input.grad)
        self.assertIsNotNone(t2_input.grad)
        
        # Gradients should not be zero
        self.assertFalse(torch.all(t1_input.grad == 0))
        self.assertFalse(torch.all(t2_input.grad == 0))


class TestTask3FusionModelFactory(unittest.TestCase):
    """Test Task 3 fusion model factory functions."""
    
    def test_create_task3_fusion_model(self):
        """Test model factory function."""
        model = create_task3_fusion_model()
        
        # Check model type
        self.assertIsInstance(model, Task3FusionModel)
        
        # Check model is in training mode
        self.assertTrue(model.training)
    
    def test_create_task3_fusion_model_eval_mode(self):
        """Test model factory function with eval mode."""
        model = create_task3_fusion_model()
        model.eval()
        
        # Check model is in eval mode
        self.assertFalse(model.training)
        
        # Test forward pass in eval mode
        batch_size = 1
        patch_size = [32, 32, 16]
        t1_input = torch.randn(batch_size, 1, *patch_size)
        t2_input = torch.randn(batch_size, 1, *patch_size)
        
        with torch.no_grad():
            output = model(t1_input, t2_input)
        
        # Check output
        self.assertEqual(output.shape, (batch_size,))
        self.assertFalse(output.requires_grad)
    
    def test_create_task3_fusion_model_pretrained_override(self):
        """Test factory function pretrained weight override."""
        # Test with pretrained enabled
        model_enabled = create_task3_fusion_model(use_pretrained=True)
        summary_enabled = model_enabled.get_model_summary()
        self.assertTrue(summary_enabled["pretrained_weights_enabled"])
        
        # Test with pretrained disabled
        model_disabled = create_task3_fusion_model(use_pretrained=False)
        summary_disabled = model_disabled.get_model_summary()
        self.assertFalse(summary_disabled["pretrained_weights_enabled"])


class TestTask3FusionModelPretrained(unittest.TestCase):
    """Test Task 3 fusion model pretrained weight loading."""
    
    def setUp(self):
        """Set up test fixtures with pretrained weight testing."""
        self.batch_size = 2
        self.patch_size = [32, 32, 16]
        
        # Create temporary checkpoint files for testing
        self.temp_dir = tempfile.mkdtemp()
        self.t1_ckpt_path = os.path.join(self.temp_dir, "t1.ckpt")
        self.t2_ckpt_path = os.path.join(self.temp_dir, "t2.ckpt")
        
        # Create mock checkpoints
        self._create_mock_checkpoint(self.t1_ckpt_path)
        self._create_mock_checkpoint(self.t2_ckpt_path)
    
    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _create_mock_checkpoint(self, ckpt_path):
        """Create a mock checkpoint file for testing."""
        # Create a simple state dict that mimics the real checkpoint structure
        state_dict = {
            "model.encoder.in_conv.conv1.conv.weight": torch.randn(64, 1, 3, 3, 3),
            "model.encoder.in_conv.conv1.conv.bias": torch.randn(64),
            "model.encoder.final_conv.conv.weight": torch.randn(512, 512, 1, 1, 1),
            "model.encoder.final_conv.conv.bias": torch.randn(512),
        }
        
        checkpoint = {
            "epoch": 100,
            "global_step": 1000,
            "state_dict": state_dict,
            "optimizer_states": [],
            "lr_schedulers": [],
            "hyper_parameters": {}
        }
        
        torch.save(checkpoint, ckpt_path)
    
    def test_pretrained_weights_disabled(self):
        """Test that pretrained weights are not loaded when disabled."""
        from task3.config import get_task3_config
        
        config = get_task3_config()
        config["use_pretrained_weights"] = False
        config["pretrained_ckpt_paths"] = {
            "t1": self.t1_ckpt_path,
            "t2": self.t2_ckpt_path
        }
        
        model = create_task3_fusion_model(config)
        
        # Model should be created successfully without loading pretrained weights
        self.assertIsInstance(model, Task3FusionModel)
        summary = model.get_model_summary()
        self.assertFalse(summary["pretrained_weights_enabled"])
    
    def test_pretrained_weights_enabled_missing_files(self):
        """Test behavior when pretrained weights are enabled but files don't exist."""
        from task3.config import get_task3_config
        
        config = get_task3_config()
        config["use_pretrained_weights"] = True
        config["pretrained_ckpt_paths"] = {
            "t1": "/nonexistent/t1.ckpt",
            "t2": "/nonexistent/t2.ckpt"
        }
        
        # Should not raise an error, should fallback gracefully
        model = create_task3_fusion_model(config)
        self.assertIsInstance(model, Task3FusionModel)
    
    def test_pretrained_weights_enabled_with_valid_files(self):
        """Test pretrained weight loading with valid checkpoint files."""
        from task3.config import get_task3_config
        
        config = get_task3_config()
        config["use_pretrained_weights"] = True
        config["pretrained_ckpt_paths"] = {
            "t1": self.t1_ckpt_path,
            "t2": self.t2_ckpt_path
        }
        config["pretrained_weight_strict"] = False
        
        model = create_task3_fusion_model(config)
        
        # Model should be created successfully
        self.assertIsInstance(model, Task3FusionModel)
        summary = model.get_model_summary()
        self.assertTrue(summary["pretrained_weights_enabled"])
    
    def test_model_forward_pass_with_pretrained(self):
        """Test that model works correctly after loading pretrained weights."""
        from task3.config import get_task3_config
        
        config = get_task3_config()
        config["use_pretrained_weights"] = True
        config["pretrained_ckpt_paths"] = {
            "t1": self.t1_ckpt_path,
            "t2": self.t2_ckpt_path
        }
        config["pretrained_weight_strict"] = False
        
        model = create_task3_fusion_model(config)
        
        # Test forward pass
        t1_input = torch.randn(self.batch_size, 1, *self.patch_size)
        t2_input = torch.randn(self.batch_size, 1, *self.patch_size)
        
        with torch.no_grad():
            output = model(t1_input, t2_input)
        
        self.assertEqual(output.shape, (self.batch_size,))
        self.assertFalse(torch.isnan(output).any())


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)

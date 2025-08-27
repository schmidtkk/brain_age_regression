"""
Task 3 Fusion Model - Hard-coded T1/T2 Dual-Modality Architecture

This module implements a simplified, hard-coded fusion model for Task 3 (Brain Age Regression)
that eliminates the complex dynamic loading mechanisms from the original implementation.

Key Features:
- Static T1/T2 dual-modality architecture
- No dynamic fusion parameters
- Hard-coded attention fusion
- Direct modality handling
- Regression head for age prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

# Import the existing attention fusion module
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.models.fusion.attention_fusion import AttentionFusion3D

# Import configuration
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from config import get_task3_config, get_task3_hyperparams


class Task3FusionModel(nn.Module):
    """
    Hard-coded Task 3 fusion model for T1/T2 dual-modality brain age regression.
    
    This model eliminates dynamic loading and implements a static architecture:
    1. T1 encoder (UNet-XL)
    2. T2 encoder (UNet-XL) 
    3. Attention fusion layer
    4. Regression head for age prediction
    
    No dynamic parameters or complex fusion modes - everything is hard-coded.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Task 3 fusion model with hard-coded architecture.
        
        Args:
            config: Optional configuration dictionary (uses default if None)
        """
        super().__init__()
        
        # Load configuration
        if config is None:
            config = get_task3_config()
        self.config = config
        
        # Load hyperparameters
        hyperparams = get_task3_hyperparams()
        self.hyperparams = hyperparams
        
        # Validate configuration
        self._validate_config()
        
        # Extract key parameters
        self.num_modalities = config["num_modalities"]
        self.patch_size = config["patch_size"]
        self.target_spacing = config["target_spacing"]
        
        # ========================================================================
        # ENCODER ARCHITECTURE (Hard-coded UNet-XL)
        # ========================================================================
        
        # T1 Encoder (fixed architecture)
        self.t1_encoder = self._create_unet_xl_encoder(
            input_channels=1,  # Single T1 channel
            starting_filters=hyperparams["model"]["unet_xl"]["starting_filters"],
            max_filters=hyperparams["model"]["unet_xl"]["max_filters"],
            depth=hyperparams["model"]["unet_xl"]["depth"]
        )
        
        # T2 Encoder (fixed architecture)
        self.t2_encoder = self._create_unet_xl_encoder(
            input_channels=1,  # Single T2 channel
            starting_filters=hyperparams["model"]["unet_xl"]["starting_filters"],
            max_filters=hyperparams["model"]["unet_xl"]["max_filters"],
            depth=hyperparams["model"]["unet_xl"]["depth"]
        )
        
        # ========================================================================
        # ATTENTION FUSION (Hard-coded, no dynamic parameters)
        # ========================================================================
        
        # Get fusion hyperparameters
        fusion_params = hyperparams["model"]["attention_fusion"]
        
        # Create attention fusion layer
        self.fusion = AttentionFusion3D(
            channels=hyperparams["model"]["unet_xl"]["max_filters"],
            num_modalities=self.num_modalities,
            use_gamma=fusion_params["use_gamma"],
            use_null_token=fusion_params["use_null_token"],
            attention_type=fusion_params["attention_type"]
        )
        
        # ========================================================================
        # REGRESSION HEAD (Hard-coded for age prediction)
        # ========================================================================
        
        # Get regression head hyperparameters
        reg_params = hyperparams["model"]["regression_head"]
        
        # Calculate input features from fusion output
        fusion_output_channels = hyperparams["model"]["unet_xl"]["max_filters"]
        
        # Build regression head layers
        layers = []
        prev_channels = fusion_output_channels
        
        for hidden_size in reg_params["hidden_layers"]:
            layers.extend([
                nn.Conv3d(prev_channels, hidden_size, kernel_size=1),
                nn.BatchNorm3d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout3d(reg_params["dropout_rate"])
            ])
            prev_channels = hidden_size
        
        # Final regression output (single value for age)
        layers.append(nn.Conv3d(prev_channels, 1, kernel_size=1))
        
        # Apply output activation if specified
        if reg_params["output_activation"] is not None:
            layers.append(reg_params["output_activation"])
        
        self.regression_head = nn.Sequential(*layers)
        
        # ========================================================================
        # AGE NORMALIZATION (Fixed values)
        # ========================================================================
        
        self.age_mean = config["age_mean"]
        self.age_std = config["age_std"]
        self.age_normalization = config["age_normalization"]
        
        # ========================================================================
        # INITIALIZATION
        # ========================================================================
        
        self._initialize_weights()
        
        print(f"✅ Task 3 Fusion Model initialized successfully!")
        print(f"   Modalities: {config['modalities']}")
        print(f"   Patch Size: {config['patch_size']}")
        print(f"   Fusion Type: {config['fusion_type']}")
        print(f"   Age Normalization: μ={self.age_mean}, σ={self.age_std}")
    
    def _validate_config(self):
        """Validate that the configuration is correct for Task 3."""
        required_keys = ["modalities", "num_modalities", "patch_size", "fusion_type"]
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required configuration key: {key}")
        
        if self.config["modalities"] != ("T1", "T2"):
            raise ValueError("Task 3 must have exactly T1 and T2 modalities")
        
        if self.config["fusion_type"] != "attention":
            raise ValueError("Task 3 must use attention fusion")
    
    def _create_unet_xl_encoder(self, input_channels: int, starting_filters: int, 
                                max_filters: int, depth: int) -> nn.Module:
        """
        Create a UNet-XL encoder with hard-coded architecture.
        
        Args:
            input_channels: Number of input channels
            starting_filters: Number of starting filters
            max_filters: Maximum number of filters
            depth: Depth of the UNet
            
        Returns:
            UNet-XL encoder module
        """
        # This is a simplified UNet-XL encoder
        # In practice, you would import the actual UNet-XL implementation
        # from the existing models.networks module
        
        class SimpleUNetXLEncoder(nn.Module):
            def __init__(self, input_channels, starting_filters, max_filters, depth):
                super().__init__()
                
                self.input_conv = nn.Conv3d(input_channels, starting_filters, 
                                           kernel_size=3, padding=1)
                
                # Encoder layers
                self.encoder_layers = nn.ModuleList()
                current_filters = starting_filters
                
                for i in range(depth):
                    next_filters = min(current_filters * 2, max_filters)
                    layer = nn.Sequential(
                        nn.Conv3d(current_filters, next_filters, kernel_size=3, padding=1),
                        nn.BatchNorm3d(next_filters),
                        nn.ReLU(inplace=True),
                        nn.Conv3d(next_filters, next_filters, kernel_size=3, padding=1),
                        nn.BatchNorm3d(next_filters),
                        nn.ReLU(inplace=True)
                    )
                    self.encoder_layers.append(layer)
                    current_filters = next_filters
                
                self.final_conv = nn.Conv3d(current_filters, max_filters, 
                                           kernel_size=1)
            
            def forward(self, x):
                # Input convolution
                x = self.input_conv(x)
                
                # Encoder layers
                for layer in self.encoder_layers:
                    x = layer(x)
                
                # Final convolution
                x = self.final_conv(x)
                
                return x
        
        return SimpleUNetXLEncoder(input_channels, starting_filters, max_filters, depth)
    
    def _initialize_weights(self):
        """Initialize model weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, t1_input: torch.Tensor, t2_input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Task 3 fusion model.
        
        Args:
            t1_input: T1 modality input [B, 1, D, H, W]
            t2_input: T2 modality input [B, 1, D, H, W]
            
        Returns:
            age_prediction: Predicted age [B, 1]
        """
        batch_size = t1_input.shape[0]
        
        # Validate input shapes (allow flexible patch sizes for testing)
        if t1_input.shape[0] != batch_size or t1_input.shape[1] != 1:
            raise ValueError(f"T1 input batch/channel shape {t1_input.shape[:2]} != expected [{batch_size}, 1]")
        if t2_input.shape[0] != batch_size or t2_input.shape[1] != 1:
            raise ValueError(f"T2 input batch/channel shape {t2_input.shape[:2]} != expected [{batch_size}, 1]")
        
        # Check that both inputs have the same spatial dimensions
        if t1_input.shape[2:] != t2_input.shape[2:]:
            raise ValueError(f"T1 and T2 spatial dimensions must match: T1{t1_input.shape[2:]} != T2{t2_input.shape[2:]}")
        
        # Store actual patch size for this forward pass
        actual_patch_size = t1_input.shape[2:]
        if actual_patch_size != self.patch_size:
            print(f"⚠️  Note: Using patch size {actual_patch_size} instead of configured {self.patch_size}")
        
        # ========================================================================
        # ENCODER FORWARD PASS
        # ========================================================================
        
        # T1 encoding
        t1_features = self.t1_encoder(t1_input)  # [B, C, D, H, W]
        
        # T2 encoding  
        t2_features = self.t2_encoder(t2_input)  # [B, C, D, H, W]
        
        # ========================================================================
        # ATTENTION FUSION
        # ========================================================================
        
        # Prepare features for fusion
        features_list = [t1_features, t2_features]
        
        # Create presence mask (both modalities always present)
        presence_mask = torch.ones(batch_size, self.num_modalities, 
                                 device=t1_input.device, dtype=torch.bool)
        
        # Apply attention fusion
        fused_features = self.fusion(features_list, presence_mask)
        
        # ========================================================================
        # REGRESSION HEAD
        # ========================================================================
        
        # Pass through regression head
        age_prediction = self.regression_head(fused_features)  # [B, 1, D, H, W]
        
        # Global average pooling to get single age value per sample
        age_prediction = F.adaptive_avg_pool3d(age_prediction, (1, 1, 1))  # [B, 1, 1, 1, 1]
        age_prediction = age_prediction.squeeze(-1).squeeze(-1).squeeze(-1)  # [B, 1]
        
        # ========================================================================
        # AGE DENORMALIZATION (if normalization was applied during training)
        # ========================================================================
        
        if self.age_normalization:
            age_prediction = age_prediction * self.age_std + self.age_mean
        
        return age_prediction
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the model architecture and parameters.
        
        Returns:
            Dictionary containing model summary information
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_type": "Task3FusionModel",
            "modalities": self.config["modalities"],
            "fusion_type": self.config["fusion_type"],
            "patch_size": self.config["patch_size"],
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "age_normalization": self.age_normalization,
            "age_mean": self.age_mean,
            "age_std": self.age_std,
        }


def create_task3_fusion_model(config: Optional[Dict[str, Any]] = None) -> Task3FusionModel:
    """
    Factory function to create a Task 3 fusion model.
    
    Args:
        config: Optional configuration dictionary
        
    Returns:
        Initialized Task3FusionModel
    """
    return Task3FusionModel(config)


if __name__ == "__main__":
    # Test model creation and forward pass
    try:
        print("🧠 Testing Task 3 Fusion Model...")
        
        # Check CUDA availability
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Using device: {device}")
        
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("   ⚠️  CUDA not available, using CPU")
        
        # Create model and move to device
        model = create_task3_fusion_model()
        model = model.to(device)
        print(f"✅ Model moved to {device}")
        
        # Print model summary
        summary = model.get_model_summary()
        print("\n📊 Model Summary:")
        for key, value in summary.items():
            print(f"   {key}: {value}")
        
        # Test forward pass with dummy data (use smaller patch for GPU memory testing)
        batch_size = 1  # Reduced from 2 to 1
        test_patch_size = [128, 128, 16]  # Smaller patch for testing to fit in GPU memory
        
        print(f"   Testing with patch size: {test_patch_size} (reduced for GPU memory)")
        
        t1_input = torch.randn(batch_size, 1, *test_patch_size, device=device)
        t2_input = torch.randn(batch_size, 1, *test_patch_size, device=device)
        
        print(f"\n🔍 Testing forward pass with input shape: {t1_input.shape}")
        print(f"   Input device: {t1_input.device}")
        
        with torch.no_grad():
            age_pred = model(t1_input, t2_input)
            print(f"✅ Forward pass successful!")
            print(f"   Input shape: T1={t1_input.shape}, T2={t2_input.shape}")
            print(f"   Output shape: {age_pred.shape}")
            print(f"   Output device: {age_pred.device}")
            print(f"   Age range: {age_pred.min().item():.2f} - {age_pred.max().item():.2f}")
        
        # Test memory usage if using CUDA
        if torch.cuda.is_available():
            print(f"\n💾 GPU Memory Usage:")
            print(f"   Allocated: {torch.cuda.memory_allocated(0) / 1e6:.1f} MB")
            print(f"   Cached: {torch.cuda.memory_reserved(0) / 1e6:.1f} MB")
        
        print("\n🎉 Task 3 Fusion Model test completed successfully!")
        
    except Exception as e:
        print(f"❌ Task 3 Fusion Model test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

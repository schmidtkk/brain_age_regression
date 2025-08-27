"""
Task 3 Configuration - Simplified and Static

This module provides a hard-coded configuration for Task 3 (Brain Age Regression)
that eliminates the complex dynamic parameters from the original implementation.

Key Changes:
- Removed fusion_mode, fusion_type, modality_mapping parameters
- Hard-coded T1/T2 dual-modality architecture
- Fixed hyperparameters for reproducible results
- Simplified configuration structure
"""

from typing import Dict, Any, Tuple, List
import os

# =============================================================================
# TASK 3 CONFIGURATION
# =============================================================================

TASK3_CONFIG: Dict[str, Any] = {
    # ========================================================================
    # Basic Task Information
    # ========================================================================
    "task_name": "Task003_FOMO3",
    "task_type": "regression",
    "task_description": "Brain Age Regression using T1 and T2 MRI modalities",
    
    # ========================================================================
    # Modality Configuration (Hard-coded, no dynamic mapping)
    # ========================================================================
    "modalities": ("T1", "T2"),
    "num_modalities": 2,
    "modality_order": ["T1", "T2"],  # Fixed order for consistency
    
    # ========================================================================
    # Model Architecture (Hard-coded, no dynamic loading)
    # ========================================================================
    "model_architecture": "unet_xl",
    "fusion_type": "attention",  # Fixed fusion strategy
    "use_multi_encoder": True,
    "encoder_architecture": "unet_xl",
    
    # ========================================================================
    # Data Processing Configuration
    # ========================================================================
    "crop_to_nonzero": True,
    "deep_supervision": False,
    "keep_aspect_ratio": True,
    "norm_op": "volume_wise_znorm",
    
    # ========================================================================
    # Output Configuration
    # ========================================================================
    "num_classes": 1,  # Single continuous output (age)
    "output_type": "regression",
    "label_extension": ".txt",
    "labels": {"regression": "Age"},
    
    # ========================================================================
    # Spatial Configuration (Fixed for Task 3)
    # ========================================================================
    "target_spacing": [0.5078, 0.7917, 6.0000],  # mm
    "target_size": [256, 256, 32],
    "patch_size": [256, 256, 32],
    "voxel_spacing": [0.5078, 0.7917, 6.0000],
    
    # ========================================================================
    # Training Configuration
    # ========================================================================
    "batch_size": 2,
    "num_workers": 4,
    "epochs": 100,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    
    # ========================================================================
    # Loss and Metrics Configuration
    # ========================================================================
    "loss_type": "mae",  # Mean Absolute Error for regression
    "loss_weights": None,  # Not applicable for regression
    "metrics": ["mae", "mse", "correlation", "r2"],
    
    # ========================================================================
    # Age Normalization (Fixed values from current implementation)
    # ========================================================================
    "age_normalization": True,
    "age_mean": 61.87,
    "age_std": 15.09,
    
    # ========================================================================
    # Augmentation Configuration (Yucca basic preset)
    # ========================================================================
    "augmentation_preset": "basic",
    "augmentation_params": {
        "spatial_transforms": True,
        "intensity_transforms": True,
        "noise_transforms": False,
        "blur_transforms": False,
    },
    
    # ========================================================================
    # Validation Configuration
    # ========================================================================
    "validation_split": 0.2,
    "k_folds": 5,
    "stratified_splitting": True,  # Age-stratified for regression
    
    # ========================================================================
    # Test-Time Augmentation (Aligned with training)
    # ========================================================================
    "tta_enabled": True,
    "tta_views": 4,  # Reduced from current implementation
    "tta_offsets": 2,  # Reduced from current implementation
    "tta_offset_frac": 0.2,  # Reduced from current implementation
    
    # ========================================================================
    # Pretrained Weights Configuration
    # ========================================================================
    "use_pretrained_weights": True,  # Master toggle for loading pretrained weights
    "pretrained_ckpt_paths": {
        "t1": "/home/weidongguo/workspace/fomo2025/baseline-codebase-main/ckpt/t1.ckpt",  # Path to T1 pretrained checkpoint
        "t2": "/home/weidongguo/workspace/fomo2025/baseline-codebase-main/ckpt/t2.ckpt"   # Path to T2 pretrained checkpoint
    },
    "pretrained_weight_strict": False,  # Allow partial weight loading
    "pretrained_weight_verbose": True,  # Log weight loading details
    
    # ========================================================================
    # Early Stopping Configuration
    # ========================================================================
    "early_stopping": True,
    "early_stopping_patience": 15,
    "early_stopping_monitor": "val/mae",
    "early_stopping_mode": "min",
    
    # ========================================================================
    # Hardware Configuration
    # ========================================================================
    "precision": "bf16-mixed",
    "num_devices": 2,
    "gradient_clip_val": 1.0,
    "gradient_clip_algo": "norm",
    
    # ========================================================================
    # Data Paths (Will be overridden by training script)
    # ========================================================================
    "data_dir": None,  # Set at runtime
    "save_dir": None,  # Set at runtime
    "pretrained_weights_path": None,  # Set at runtime
}

# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_task3_config(config: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate that the Task 3 configuration is correct and complete.
    
    Args:
        config: Configuration dictionary to validate
        
    Returns:
        Tuple of (is_valid, errors_list)
    """
    errors = []
    
    try:
        required_keys = [
            "task_name", "task_type", "modalities", "model_architecture",
            "fusion_type", "patch_size", "target_spacing", "loss_type"
        ]
        
        # Check required keys
        for key in required_keys:
            if key not in config:
                errors.append(f"Missing required configuration key: {key}")
        
        # Validate modalities
        if config.get("modalities") != ("T1", "T2"):
            errors.append("Task 3 must have exactly T1 and T2 modalities")
        
        # Validate task type
        if config.get("task_type") != "regression":
            errors.append("Task 3 must be regression task")
        
        # Validate model architecture
        if config.get("model_architecture") != "unet_xl":
            errors.append("Task 3 must use UNet-XL architecture")
        
        # Validate fusion type
        if config.get("fusion_type") != "attention":
            errors.append("Task 3 must use attention fusion")
        
        # Validate patch size
        expected_patch_size = [256, 256, 32]
        if config.get("patch_size") != expected_patch_size:
            errors.append(f"Task 3 patch size must be {expected_patch_size}")
        
        # Validate pretrained weights configuration
        if config.get("use_pretrained_weights", False):
            pretrained_paths = config.get("pretrained_ckpt_paths", {})
            if not isinstance(pretrained_paths, dict):
                errors.append("pretrained_ckpt_paths must be a dictionary")
            else:
                for modality, path in pretrained_paths.items():
                    if not isinstance(path, str):
                        errors.append(f"Pretrained path for {modality} must be a string")
                    elif config.get("use_pretrained_weights") and not os.path.exists(path):
                        errors.append(f"Pretrained checkpoint not found: {path}")
        
        return len(errors) == 0, errors
        
    except Exception as e:
        errors.append(f"Configuration validation error: {e}")
        return False, errors

def get_task3_config() -> Dict[str, Any]:
    """
    Get the validated Task 3 configuration.
    
    Returns:
        Validated configuration dictionary
        
    Raises:
        ValueError: If configuration validation fails
    """
    import copy
    config = copy.deepcopy(TASK3_CONFIG)  # Use deep copy to avoid mutations
    is_valid, errors = validate_task3_config(config)
    if not is_valid:
        raise ValueError(f"Task 3 configuration validation failed: {errors}")
    return config

# =============================================================================
# CONFIGURATION UTILITIES
# =============================================================================

def print_task3_config_summary():
    """Print a summary of the Task 3 configuration."""
    config = get_task3_config()
    
    print("=" * 60)
    print("TASK 3 CONFIGURATION SUMMARY")
    print("=" * 60)
    print(f"Task Name: {config['task_name']}")
    print(f"Task Type: {config['task_type']}")
    print(f"Modalities: {', '.join(config['modalities'])}")
    print(f"Model Architecture: {config['model_architecture']}")
    print(f"Fusion Type: {config['fusion_type']}")
    print(f"Patch Size: {config['patch_size']}")
    print(f"Loss Function: {config['loss_type']}")
    print(f"Age Normalization: μ={config['age_mean']}, σ={config['age_std']}")
    print(f"K-Folds: {config['k_folds']}")
    print(f"TTA: {config['tta_views']} views, {config['tta_offsets']} offsets")
    print("=" * 60)

if __name__ == "__main__":
    # Test configuration validation
    try:
        config = get_task3_config()
        print("✅ Task 3 configuration validation passed!")
        print_task3_config_summary()
    except ValueError as e:
        print(f"❌ Task 3 configuration validation failed: {e}")
        exit(1)

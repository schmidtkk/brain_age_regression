"""
Task 3 Configuration - Compact and Minimal

Consolidated configuration for Task 3 (Brain Age Regression) with T1/T2 modalities.
All parameters are hard-coded for reproducibility and simplicity.
"""

from typing import Dict, Any, List, Tuple
import os

# Task 3 Configuration

# raw niigz location: /data/weidong/fomo_finetune/fomo-task3
# preprocessed npy location: /data/weidong/fomo-finetune/Task003_FOMO3_fusion

TASK3_CONFIG: Dict[str, Any] = {
    # Basic Task Information
    "task_name": "Task003_FOMO3",
    "task_type": "regression",
    "task_description": "Brain Age Regression using T1 and T2 MRI modalities",

    # Modality Configuration
    "modalities": ("T1", "T2"),
    "num_modalities": 2,
    "modality_order": ["T1", "T2"],
    "use_single_modality": True,  # Set to True to use T2 only
    "single_modality": "T2",       # Which modality to use when single_modality is True

    # Yucca Pipeline Configuration for Training/Inference
    "use_yucca_pipeline": True,     # Use Yucca preprocessing pipeline
    "yucca_input_format": "npy",    # Training uses npy format
    "yucca_inference_format": "nii.gz",  # Inference uses nii.gz format

    # Data Directories (IMPORTANT - DO NOT MIX THESE!)
    "raw_data_dir": "/data/weidong/fomo_finetune/fomo-task3",        # Raw nii.gz files for inference
    "preprocessed_data_dir": "/data/weidong/fomo-finetune/Task003_FOMO3_fusion",  # Pre-processed npy files for training

    # Data Pipeline Selection (NEW)
    "data_pipeline": "yucca",  # "yucca" or "monai" - Controls which preprocessing pipeline to use
    
    # Preprocessing Backend Configuration
    "use_monai_preprocessing": False,  # Set to True to use MONAI instead of Yucca
    "monai_available": False,  # Will be set to True if MONAI imports successfully
    
    # MONAI is REQUIRED: pip install monai[all] nibabel
    # MONAI offers more advanced augmentations
    "monai_target_spacing": [0.5078, 0.7917, 6.0000],  # Same as Yucca for consistency
    "monai_patch_size": [256, 256, 32],

    # Model Architecture
    "model_architecture": "unet_xl",
    "fusion_type": "attention",
    "encoder_architecture": "unet_xl",

    # Data Processing
    "crop_to_nonzero": True,
    "norm_op": "volume_wise_znorm",

    # Output Configuration
    "num_classes": 1,
    "output_type": "regression",
    "label_extension": ".txt",
    "labels": {"regression": "Age"},

    # Spatial Configuration
    "target_spacing": [0.5078, 0.7917, 6.0000],
    "patch_size": [256, 256, 32],

    # Training Configuration
    "batch_size": 1,  # Set to 1 as requested
    "num_workers": 4,
    "epochs": 5,
    "learning_rate": 1e-4,
    "base_lr": 1e-4,         # Head/other layers LR
    "encoder_lr": 1e-5,      # Encoder LR
    "weight_decay": 1e-5,

    # Learning Rate Scheduler
    "lr_scheduler": "warmup_cosine_linear",
    "lr_warmup_epochs": 5,
    "warmup_start_lr": 1e-7,
    "min_lr": 1e-6,
    "final_min_lr": 1e-7,
    "cosine_epochs": 70,
    "linear_epochs": 25,

    # Epoch-based Training
    "log_every_n_epochs": 1,  # Log every epoch
    "val_every_n_epochs": 1,  # Validate every epoch
    "plot_every_n_epochs": 1,  # Plot every epoch
    "max_steps": 10000,

    # Loss and Metrics
    "loss_type": "mae",
    "metrics": ["mae", "mse", "correlation", "r2"],

    # Age Normalization
    "age_normalization": True,
    "age_mean": 61.87,
    "age_std": 15.09,

    # Validation
    "validation_split": 0.2,
    "k_folds": 5,
    "stratified_splitting": True,

    # Test-Time Augmentation
    "tta_enabled": True,
    "tta_views": 4,
    "tta_offsets": 2,
    "tta_offset_frac": 0.2,

    # Pretrained Weights
    "use_pretrained_weights": True,
    "pretrained_ckpt_paths": {
        "t1": os.environ.get("T1_CKPT_PATH", "/home/weidongguo/workspace/fomo2025/baseline-codebase-main/ckpt/t1.ckpt"),
        "t2": os.environ.get("T2_CKPT_PATH", "/home/weidongguo/workspace/fomo2025/baseline-codebase-main/ckpt/t2.ckpt")
    },
    "pretrained_weight_strict": False,
    "pretrained_weight_verbose": True,

    # Early Stopping
    "early_stopping": False,  # Enable early stopping for better training efficiency
    "early_stopping_patience": 15,
    "early_stopping_monitor": "val/mae",
    "early_stopping_mode": "min",

    # Hardware
    "precision": "bf16-mixed",
    "num_devices": 1,
    "devices": [0],  # Use GPU 0
    "gradient_clip_val": 1.0,
    "gradient_clip_algo": "norm",
}

# Model Architecture Hyperparameters

MODEL_HYPERPARAMS = {
    # UNet-XL Architecture
    "unet_xl": {
        "starting_filters": 64,
        "max_filters": 512,
        "depth": 5,
        "conv_kernel_size": 3,
        "pool_kernel_size": 2,
        "dropout_rate": 0.1,
        "batch_norm": True,
        "group_norm": False,
    },

    # Attention Fusion
    "attention_fusion": {
        "attention_heads": 8,
        "attention_dropout": 0.1,
        "fusion_channels": 256,
        "use_gamma": True,
        "use_null_token": False,
        "attention_type": "hybrid",
    },

    # Regression Head
    "regression_head": {
        "hidden_layers": [512, 256, 128],
        "dropout_rate": 0.2,
        "activation": "relu",
        "output_activation": None,
    }
}

# Training Hyperparameters

TRAINING_HYPERPARAMS = {
    # Basic Training
    "epochs": 5,
    "batch_size": 1,
    "num_workers": 4,
    "pin_memory": True,
    "persistent_workers": True,

    # Learning Rate Schedule
    "learning_rate": 1e-4,  # Legacy parameter, kept for backward compatibility
    "base_lr": 1e-4,        # Learning rate for head and other layers
    "encoder_lr": 1e-5,     # Learning rate for encoder layers
    "weight_decay": 1e-5,
    "lr_scheduler": "warmup_cosine_linear",  # Updated default scheduler
    "lr_warmup_epochs": 5,
    "lr_warmup_factor": 0.1,
    "min_lr": 1e-6,
    "final_min_lr": 1e-7,   # Final learning rate for linear decay phase
    "cosine_epochs": 70,     # Number of epochs for cosine annealing
    "linear_epochs": 25,     # Number of epochs for linear decay

    # Epoch-based Training
    "log_every_n_epochs": 1,  # Log every epoch
    "val_every_n_epochs": 1,  # Validate every epoch
    "plot_every_n_epochs": 1,  # Plot every epoch
    "max_steps": 10000,
}

# Optimization Hyperparameters

OPTIMIZATION_HYPERPARAMS = {
    "optimizer": "adamw",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "gradient_clip_val": 1.0,
    "gradient_clip_algo": "norm",
    "accumulate_grad_batches": 1,
    "precision": "bf16-mixed",
    "amp_backend": "native",
}

# Add optimization parameters to TRAINING_HYPERPARAMS
TRAINING_HYPERPARAMS.update(OPTIMIZATION_HYPERPARAMS)

# =============================================================================
# DATA PROCESSING HYPERPARAMETERS
# =============================================================================

DATA_PROCESSING_HYPERPARAMS = {
    # Preprocessing
    "crop_to_nonzero": True,
    "normalize_intensities": True,
    "intensity_clip_range": [0.5, 99.5],  # Percentiles

    # Augmentation (when enabled)
    "augmentation": {
        "rotation_range": [-10, 10],
        "scale_range": [0.9, 1.1],
        "flip_probability": 0.5,
        "elastic_deformation": False,
    },

    # Patch Extraction
    "patch_overlap": 0.5,
    "min_patch_coverage": 0.1,

    # Caching
    "cache_dataset": True,
    "cache_dir": "./cache",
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
    is_valid, errors = validate_task3_config(TASK3_CONFIG)
    if not is_valid:
        raise ValueError(f"Task 3 configuration validation failed: {errors}")
    return TASK3_CONFIG

def get_model_hyperparams() -> Dict[str, Any]:
    """Get model architecture hyperparameters."""
    return MODEL_HYPERPARAMS

def get_training_hyperparams() -> Dict[str, Any]:
    """Get training hyperparameters."""
    return TRAINING_HYPERPARAMS

def get_optimization_hyperparams() -> Dict[str, Any]:
    """Get optimization hyperparameters."""
    return OPTIMIZATION_HYPERPARAMS

def get_data_processing_hyperparams() -> Dict[str, Any]:
    """Get data processing hyperparameters."""
    return DATA_PROCESSING_HYPERPARAMS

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


def normalize_age(age: float, age_mean: float = 61.87, age_std: float = 15.09) -> float:
    """
    Normalize age for training.

    Args:
        age: Raw age value
        age_mean: Mean age for normalization
        age_std: Standard deviation for normalization

    Returns:
        Normalized age value
    """
    return (age - age_mean) / age_std


def denormalize_age(normalized_age: float, age_mean: float = 61.87, age_std: float = 15.09) -> float:
    """
    Denormalize age for inference.

    Args:
        normalized_age: Normalized age value
        age_mean: Mean age for denormalization
        age_std: Standard deviation for denormalization

    Returns:
        Raw age value
    """
    return normalized_age * age_std + age_mean

if __name__ == "__main__":
    # Test configuration validation
    try:
        config = get_task3_config()
        print("Task 3 configuration validation passed!")
        print_task3_config_summary()
    except ValueError as e:
        print(f"Task 3 configuration validation failed: {e}")
        exit(1)

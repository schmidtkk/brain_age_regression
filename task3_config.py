"""
Task 3 Configuration - Simplified and Clean

Simplified configuration for Task 3 (Brain Age Regression) with T1/T2 modalities.
Single flat dictionary with minimal complexity.
"""

from typing import Dict, Any
import os

# Task 3 Configuration - Single source of truth (flat structure)

CONFIG: Dict[str, Any] = {
    # =============================================================================
    # TASK DEFINITION
    # =============================================================================
    "task_name": "Task003_FOMO3",
    "task_type": "regression",
    "task_description": "Brain Age Regression using T1 and T2 MRI modalities",
    
    # =============================================================================
    # DATA CONFIGURATION
    # =============================================================================
    # Data Paths
    "raw_data_dir": "/data/weidong/fomo_finetune/fomo-task3",
    "preprocessed_data_dir": "/data/weidong/fomo-finetune/Task003_FOMO3_fusion",
    
    # Modality Settings
    "modalities": ("T1", "T2"),
    "num_modalities": 2,
    "use_single_modality": True,   # Set to True to match T2-only training mode
    "single_modality": "T2",       # Which modality when single_modality=True
    
    # Data Pipeline
    "data_pipeline": "yucca",  # "yucca" or "monai"
    "use_monai_preprocessing": False,  # Enable MONAI preprocessing instead of Yucca
    "yucca_input_format": "npy",
    "yucca_inference_format": "nii.gz",
    
    # Data Processing
    "crop_to_nonzero": True,
    "normalize_intensities": True,
    "intensity_clip_range": [0.5, 99.5],
    "target_spacing": [0.5078, 0.7917, 6.0000],
    "target_size": None,  # CRITICAL: Must match original fomo3_fusion.py
    "patch_size": [256, 256, 32],
    
    # Stage 2 Augmentation Preset (Research-Based Upgrades)
    "stage2_augmentation_preset": "research",  # "basic", "none", "advanced", "research"
    # - "basic": Light augmentation with research-informed parameters
    # - "none": No augmentation, deterministic crop/pad only
    # - "advanced": Aggressive augmentation with full intensity pipeline  
    # - "research": Exact replication of best-performing papers (recommended)
    #   * Based on "Brain Age Prediction of Children" (2020) & "Accurate brain age prediction" (2021)
    #   * Spatial: rotation ±15°, scaling 0.85-1.15, elastic deformation
    #   * Intensity: gamma 0.85-1.15, noise, bias field simulation
    #   * Optimized for brain age regression with thick slices (6mm z-spacing)
    
    # =============================================================================
    # MODEL ARCHITECTURE
    # =============================================================================
    "model_architecture": "unet_xl",
    "fusion_type": "attention",
    
    # UNet-XL Settings
    "starting_filters": 64,
    "max_filters": 512,
    "depth": 5,
    "conv_kernel_size": 3,
    "pool_kernel_size": 2,
    "dropout_rate": 0.1,
    
    # Attention Fusion
    "attention_heads": 8,
    "attention_dropout": 0.1,
    "fusion_channels": 256,
    "attention_type": "hybrid",
    "use_gamma": True,
    "use_null_token": False,
    
    # Regression Head
    "regression_hidden_layers": [512, 256, 128],
    "regression_dropout_rate": 0.2,
    
    # =============================================================================
    # TRAINING CONFIGURATION
    # =============================================================================
    # Basic Training
    "epochs": 10,  # Increased for real testing
    "batch_size": 1,
    "num_workers": 8,  # Increased for better data loading performance
    "pin_memory": True,  # Enable pinned memory for faster GPU transfer
    "persistent_workers": True,  # Keep workers alive between epochs (reduces overhead)
    "prefetch_factor": 4,  # Number of batches to prefetch per worker (default: 2, higher = more memory but faster)
    
    # Learning Rates
    "learning_rate": 1e-4,    # Main learning rate
    "base_lr": 1e-4,          # Head/other layers LR
    "encoder_lr": 1e-5,       # Encoder LR (lower for pretrained)
    "weight_decay": 1e-5,
    
    # Learning Rate Scheduler
    "lr_scheduler": "warmup_cosine_linear",
    "lr_warmup_epochs": 5,
    "warmup_start_lr": 1e-7,
    "min_lr": 1e-6,
    "final_min_lr": 1e-7,
    "cosine_epochs": 70,
    "linear_epochs": 25,
    
    # Optimization
    "optimizer": "adamw",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "gradient_clip_val": 1.0,
    "gradient_clip_algo": "norm",
    
    # =============================================================================
    # VALIDATION & CROSS-VALIDATION
    # =============================================================================
    "k_folds": 5,
    "validation_split": 0.2,
    "stratified_splitting": True,
    "random_seed": 42,
    
    # =============================================================================
    # LOSS & METRICS
    # =============================================================================
    "loss_type": "mae",
    "metrics": ["mae", "mse", "correlation", "r2"],
    
    # Age Normalization
    "age_normalization": True,
    "age_mean": 61.87,
    "age_std": 15.09,
    
    # =============================================================================
    # PRETRAINED WEIGHTS
    # =============================================================================
    "use_pretrained_weights": True,
    "pretrained_ckpt_paths": {
        "t1": os.environ.get("T1_CKPT_PATH", "/home/weidongguo/workspace/fomo2025/baseline-codebase-main/ckpt/t1.ckpt"),
        "t2": os.environ.get("T2_CKPT_PATH", "/home/weidongguo/workspace/fomo2025/baseline-codebase-main/ckpt/t2.ckpt")
    },
    "pretrained_weight_strict": False,
    "pretrained_weight_verbose": True,
    
    # =============================================================================
    # TRAINING BEHAVIOR
    # =============================================================================
    # Early Stopping (disabled by default)
    "early_stopping": False,
    "early_stopping_patience": 15,
    "early_stopping_monitor": "val/mae",
    "early_stopping_mode": "min",
    
    # Logging & Monitoring
    "log_every_n_epochs": 1,
    "val_every_n_epochs": 1,
    "plot_every_n_epochs": 1,
    
    # =============================================================================
    # TEST-TIME AUGMENTATION
    # =============================================================================
    "tta_enabled": True,
    "tta_views": 4,
    "tta_offsets": 2,
    "tta_offset_frac": 0.2,
    "tta_variants": 4,  # For inference reporting
    
    # =============================================================================
    # K-FOLD ENSEMBLE
    # =============================================================================
    "kfold_models": 5,  # Number of models in k-fold ensemble
    
    # =============================================================================
    # HARDWARE CONFIGURATION
    # =============================================================================
    "precision": "bf16-mixed",
    "num_devices": 1,
    "devices": [0],
    "accelerator": "gpu",
    
    # =============================================================================
    # OUTPUT CONFIGURATION
    # =============================================================================
    "num_classes": 1,
    "output_type": "regression",
    "label_extension": ".txt",
}


# =============================================================================
# SIMPLIFIED CONFIGURATION ACCESS
# =============================================================================

def get_config() -> Dict[str, Any]:
    """
    Get the main configuration dictionary.
    
    Returns:
        Configuration dictionary
    """
    return CONFIG


def validate_config(config: Dict[str, Any] = None) -> bool:
    """
    Simple configuration validation.
    
    Args:
        config: Configuration to validate (uses main CONFIG if None)
        
    Returns:
        True if valid, raises ValueError if invalid
    """
    if config is None:
        config = CONFIG
    
    # Check required keys
    required_keys = [
        "task_name", "task_type", "modalities", "model_architecture",
        "fusion_type", "patch_size", "target_spacing", "loss_type"
    ]
    
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required configuration key: {key}")
    
    # Basic validation
    if config["task_type"] != "regression":
        raise ValueError("Task 3 must be regression task")
    
    if config["modalities"] != ("T1", "T2"):
        raise ValueError("Task 3 must have exactly T1 and T2 modalities")
    
    return True


def normalize_age(age: float, config: Dict[str, Any] = None) -> float:
    """Normalize age for training."""
    if config is None:
        config = CONFIG
    return (age - config["age_mean"]) / config["age_std"]


def denormalize_age(normalized_age: float, config: Dict[str, Any] = None) -> float:
    """Denormalize age for inference."""
    if config is None:
        config = CONFIG
    return normalized_age * config["age_std"] + config["age_mean"]


def print_config_summary():
    """Print a summary of the configuration."""
    config = CONFIG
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
    print("=" * 60)


# =============================================================================
# BACKWARD COMPATIBILITY (for existing code)
# =============================================================================

# Main accessor (replaces get_task3_config)
def get_task3_config() -> Dict[str, Any]:
    """Backward compatibility accessor."""
    return get_config()


# Legacy nested accessors (simplified to return flat config subsets)
def get_model_hyperparams() -> Dict[str, Any]:
    """Get model-related parameters from main config."""
    config = CONFIG
    return {
        "unet_xl": {
            "starting_filters": config["starting_filters"],
            "max_filters": config["max_filters"],
            "depth": config["depth"],
            "conv_kernel_size": config["conv_kernel_size"],
            "pool_kernel_size": config["pool_kernel_size"],
            "dropout_rate": config["dropout_rate"],
            "batch_norm": True,
            "group_norm": False,
        },
        "attention_fusion": {
            "attention_heads": config["attention_heads"],
            "attention_dropout": config["attention_dropout"],
            "fusion_channels": config["fusion_channels"],
            "attention_type": config["attention_type"],
            "use_gamma": config["use_gamma"],
            "use_null_token": config["use_null_token"],
        },
        "regression_head": {
            "hidden_layers": config["regression_hidden_layers"],
            "dropout_rate": config["regression_dropout_rate"],
            "activation": "relu",
            "output_activation": None,
        }
    }


def get_training_hyperparams() -> Dict[str, Any]:
    """Get training-related parameters from main config.""" 
    config = CONFIG
    return {
        "epochs": config["epochs"],
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": config["pin_memory"],
        "learning_rate": config["learning_rate"],
        "base_lr": config["base_lr"],
        "encoder_lr": config["encoder_lr"],
        "weight_decay": config["weight_decay"],
        "lr_scheduler": config["lr_scheduler"],
        "optimizer": config["optimizer"],
        "adam_beta1": config["adam_beta1"],
        "adam_beta2": config["adam_beta2"],
        "adam_epsilon": config["adam_epsilon"],
        "min_lr": config["min_lr"],
        "final_min_lr": config["final_min_lr"],
        "gradient_clip_val": config["gradient_clip_val"],
        "log_every_n_epochs": config["log_every_n_epochs"],
        "val_every_n_epochs": config["val_every_n_epochs"],
        "lr_warmup_epochs": config["lr_warmup_epochs"],
        "warmup_start_lr": config["warmup_start_lr"],
        "cosine_epochs": config["cosine_epochs"],
        "linear_epochs": config["linear_epochs"],
    }


def get_optimization_hyperparams() -> Dict[str, Any]:
    """Get optimization-related parameters from main config."""
    config = CONFIG
    return {
        "optimizer": config["optimizer"],
        "adam_beta1": config["adam_beta1"],
        "adam_beta2": config["adam_beta2"],
        "adam_epsilon": config["adam_epsilon"],
        "gradient_clip_val": config["gradient_clip_val"],
        "gradient_clip_algo": config["gradient_clip_algo"],
        "precision": config["precision"],
    }


def get_data_processing_hyperparams() -> Dict[str, Any]:
    """Get data processing parameters from main config."""
    config = CONFIG
    return {
        "crop_to_nonzero": config["crop_to_nonzero"],
        "normalize_intensities": config["normalize_intensities"],
        "intensity_clip_range": config["intensity_clip_range"],
        "target_spacing": config["target_spacing"],
        "patch_size": config["patch_size"],
        "stage2_augmentation_preset": config["stage2_augmentation_preset"],
    }


# Legacy function names
print_task3_config_summary = print_config_summary


if __name__ == "__main__":
    # Test configuration validation
    try:
        validate_config()
        print("Configuration validation passed!")
        print_config_summary()
    except ValueError as e:
        print(f"Configuration validation failed: {e}")
        exit(1)

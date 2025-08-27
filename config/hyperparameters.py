"""
Task 3 Hyperparameters - Fixed and Reproducible

This module contains all the hyperparameters for Task 3 training, hard-coded
to ensure reproducible results and eliminate the need for complex parameter passing.

Key Features:
- All hyperparameters are fixed and documented
- No dynamic parameter loading
- Clear organization by category
- Validation functions included
"""

from typing import Dict, Any, List, Tuple

# =============================================================================
# MODEL ARCHITECTURE HYPERPARAMETERS
# =============================================================================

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
        "attention_type": "hybrid",  # channel + spatial
    },
    
    # Regression Head
    "regression_head": {
        "hidden_layers": [512, 256, 128],
        "dropout_rate": 0.2,
        "activation": "relu",
        "output_activation": None,  # Linear for regression
    }
}

# =============================================================================
# TRAINING HYPERPARAMETERS
# =============================================================================

TRAINING_HYPERPARAMS = {
    # Basic Training
    "epochs": 100,
    "batch_size": 2,
    "num_workers": 4,
    "pin_memory": True,
    "persistent_workers": True,
    
    # Learning Rate Schedule
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "lr_scheduler": "cosine_annealing",
    "lr_warmup_epochs": 5,
    "lr_warmup_factor": 0.1,
    "min_lr": 1e-6,
    
    # Phase-based Training (from current implementation)
    "phase1_epochs": 4,
    "phase1_head_lr": 1e-3,
    "phase1_encoder_lr": 0.0,  # Frozen encoder
    
    "phase2_epochs": 96,  # Remaining epochs
    "phase2_head_lr": 3e-4,
    "phase2_encoder_lr": 3e-5,
    
    # Optimization
    "optimizer": "adamw",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    
    # Gradient Handling
    "gradient_clip_val": 1.0,
    "gradient_clip_algo": "norm",
    "accumulate_grad_batches": 1,
    
    # Mixed Precision
    "precision": "bf16-mixed",
    "amp_backend": "native",
}

# =============================================================================
# DATA PROCESSING HYPERPARAMETERS
# =============================================================================

DATA_HYPERPARAMS = {
    # Patch Configuration
    "patch_size": [256, 256, 32],
    "target_spacing": [0.5078, 0.7917, 6.0000],
    "target_size": [256, 256, 32],
    
    # Preprocessing
    "crop_to_nonzero": True,
    "normalization": "volume_wise_znorm",
    "keep_aspect_ratio": True,
    
    # Augmentation (Yucca basic preset)
    "augmentation": {
        "spatial_transforms": True,
        "rotation_range": [-15, 15],  # degrees
        "scaling_range": [0.85, 1.15],
        "translation_range": [-0.1, 0.1],  # fraction of patch size
        
        "intensity_transforms": True,
        "brightness_range": [0.8, 1.2],
        "contrast_range": [0.8, 1.2],
        "gamma_range": [0.8, 1.2],
        
        "noise_transforms": False,
        "blur_transforms": False,
    },
    
    # Data Loading
    "num_modalities": 2,  # T1, T2
    "modality_order": ["T1", "T2"],
    "label_extension": ".txt",
}

# =============================================================================
# VALIDATION HYPERPARAMETERS
# =============================================================================

VALIDATION_HYPERPARAMS = {
    # K-Fold Configuration
    "k_folds": 5,
    "stratified_splitting": True,
    "random_seed": 42,
    "shuffle": True,
    
    # Validation Frequency
    "val_check_interval": 1.0,  # Every epoch
    "num_sanity_val_steps": 0,
    
    # Test-Time Augmentation (Aligned with training)
    "tta_enabled": True,
    "tta_views": 4,  # Reduced from current 12
    "tta_offsets": 2,  # Reduced from current 3
    "tta_offset_frac": 0.2,  # Reduced from current 0.25
    
    # Early Stopping
    "early_stopping": True,
    "early_stopping_patience": 15,
    "early_stopping_monitor": "val/mae",
    "early_stopping_mode": "min",
    "early_stopping_min_delta": 0.001,
}

# =============================================================================
# LOSS AND METRICS HYPERPARAMETERS
# =============================================================================

LOSS_HYPERPARAMS = {
    # Loss Function
    "loss_type": "mae",  # Mean Absolute Error
    "loss_reduction": "mean",
    
    # Age Normalization (from current implementation)
    "age_normalization": True,
    "age_mean": 61.87,
    "age_std": 15.09,
    
    # Label Smoothing (not applicable for regression)
    "label_smoothing": 0.0,
    
    # Metrics
    "metrics": ["mae", "mse", "correlation", "r2"],
    "metric_monitor": "val/mae",
    "metric_mode": "min",
}

# =============================================================================
# MODEL CHECKPOINT HYPERPARAMETERS
# =============================================================================

CHECKPOINT_HYPERPARAMS = {
    # Checkpoint Saving
    "save_top_k": 3,
    "save_last": True,
    "checkpoint_monitor": "val/mae",
    "checkpoint_mode": "min",
    "checkpoint_filename": "task3_fold{fold}_epoch{epoch}_mae{val/mae:.3f}",
    
    # Model Loading
    "load_best_model": True,
    "strict_loading": False,
    "map_location": "auto",
}

# =============================================================================
# HARDWARE HYPERPARAMETERS
# =============================================================================

HARDWARE_HYPERPARAMS = {
    # Device Configuration
    "num_devices": 2,
    "device_type": "cuda",
    "cuda_visible_devices": "0,1",
    
    # Memory Management
    "pin_memory": True,
    "non_blocking": True,
    "find_unused_parameters": False,
    
    # Distributed Training
    "strategy": "ddp",
    "sync_batchnorm": True,
    "gradient_as_bucket_view": True,
}

# =============================================================================
# LOGGING HYPERPARAMETERS
# =============================================================================

LOGGING_HYPERPARAMS = {
    # Logging Frequency
    "log_every_n_steps": 50,
    "log_validation_frequency": 1,
    
    # Logging Content
    "log_gradients": False,
    "log_learning_rate": True,
    "log_hyperparameters": True,
    
    # Experiment Tracking
    "experiment_name": "fomo3_brain_age_256_kfold",
    "project_name": "FOMO_Task3",
    "tags": ["brain_age", "regression", "t1_t2", "fusion"],
}

# =============================================================================
# COMPLETE HYPERPARAMETER DICTIONARY
# =============================================================================

TASK3_HYPERPARAMS = {
    "MODEL_HYPERPARAMS": MODEL_HYPERPARAMS,
    "TRAINING_HYPERPARAMS": TRAINING_HYPERPARAMS,
    "DATA_HYPERPARAMS": DATA_HYPERPARAMS,
    "VALIDATION_HYPERPARAMS": VALIDATION_HYPERPARAMS,
    "LOSS_HYPERPARAMS": LOSS_HYPERPARAMS,
    "CHECKPOINT_HYPERPARAMS": CHECKPOINT_HYPERPARAMS,
    "HARDWARE_HYPERPARAMS": HARDWARE_HYPERPARAMS,
    "LOGGING_HYPERPARAMS": LOGGING_HYPERPARAMS,
}

# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_hyperparameters(hyperparams: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate that all hyperparameters are within acceptable ranges.
    
    Args:
        hyperparams: Complete hyperparameter dictionary
        
    Returns:
        Tuple of (is_valid, errors_list)
    """
    errors = []
    
    try:
        # Validate learning rates
        if hyperparams["TRAINING_HYPERPARAMS"]["learning_rate"] <= 0:
            errors.append("Learning rate must be positive")
        
        if hyperparams["TRAINING_HYPERPARAMS"]["weight_decay"] < 0:
            errors.append("Weight decay must be non-negative")
        
        # Validate patch size
        patch_size = hyperparams["DATA_HYPERPARAMS"]["patch_size"]
        if len(patch_size) != 3:
            errors.append("Patch size must have 3 dimensions")
        
        if any(size <= 0 for size in patch_size):
            errors.append("All patch dimensions must be positive")
        
        # Validate k-folds
        if hyperparams["VALIDATION_HYPERPARAMS"]["k_folds"] < 2:
            errors.append("K-folds must be at least 2")
        
        # Validate age normalization
        if hyperparams["LOSS_HYPERPARAMS"]["age_std"] <= 0:
            errors.append("Age standard deviation must be positive")
        
        # Validate model parameters
        if hyperparams["MODEL_HYPERPARAMS"]["unet_xl"]["starting_filters"] <= 0:
            errors.append("Starting filters must be positive")
        
        if hyperparams["MODEL_HYPERPARAMS"]["unet_xl"]["max_filters"] <= 0:
            errors.append("Max filters must be positive")
        
        # Check required categories exist
        required_categories = [
            "MODEL_HYPERPARAMS", "TRAINING_HYPERPARAMS", "DATA_HYPERPARAMS",
            "VALIDATION_HYPERPARAMS", "LOSS_HYPERPARAMS", "CHECKPOINT_HYPERPARAMS",
            "HARDWARE_HYPERPARAMS", "LOGGING_HYPERPARAMS"
        ]
        
        for category in required_categories:
            if category not in hyperparams:
                errors.append(f"Missing required category: {category}")
        
        return len(errors) == 0, errors
        
    except KeyError as e:
        errors.append(f"Missing hyperparameter key: {e}")
        return False, errors
    except Exception as e:
        errors.append(f"Validation error: {e}")
        return False, errors

def get_task3_hyperparams() -> Dict[str, Any]:
    """
    Get the complete, validated Task 3 hyperparameters.
    
    Returns:
        Complete hyperparameter dictionary
        
    Raises:
        ValueError: If validation fails
    """
    import copy
    hyperparams = copy.deepcopy(TASK3_HYPERPARAMS)  # Use deep copy to avoid mutations
    is_valid, errors = validate_hyperparameters(hyperparams)
    if not is_valid:
        raise ValueError(f"Hyperparameter validation failed: {errors}")
    return hyperparams

# =============================================================================
# HYPERPARAMETER UTILITIES
# =============================================================================

def print_hyperparams_summary():
    """Print a summary of the Task 3 hyperparameters."""
    hyperparams = get_task3_hyperparams()
    
    print("=" * 80)
    print("TASK 3 HYPERPARAMETERS SUMMARY")
    print("=" * 80)
    
    print(f"Model Architecture: UNet-XL with {hyperparams['model']['unet_xl']['starting_filters']} starting filters")
    print(f"Patch Size: {hyperparams['data']['patch_size']}")
    print(f"Learning Rate: {hyperparams['training']['learning_rate']}")
    print(f"Batch Size: {hyperparams['training']['batch_size']}")
    print(f"Epochs: {hyperparams['training']['epochs']}")
    print(f"K-Folds: {hyperparams['validation']['k_folds']}")
    print(f"TTA: {hyperparams['validation']['tta_views']} views, {hyperparams['validation']['tta_offsets']} offsets")
    print(f"Age Normalization: μ={hyperparams['loss']['age_mean']}, σ={hyperparams['loss']['age_std']}")
    print(f"Loss Function: {hyperparams['loss']['loss_type']}")
    print("=" * 80)

def get_phase_learning_rates(epoch: int) -> Tuple[float, float]:
    """
    Get learning rates for head and encoder based on training phase.
    
    Args:
        epoch: Current training epoch
        
    Returns:
        Tuple of (head_lr, encoder_lr)
    """
    hyperparams = get_task3_hyperparams()
    
    if epoch < hyperparams["training"]["phase1_epochs"]:
        return (
            hyperparams["training"]["phase1_head_lr"],
            hyperparams["training"]["phase1_encoder_lr"]
        )
    else:
        return (
            hyperparams["training"]["phase2_head_lr"],
            hyperparams["training"]["phase2_encoder_lr"]
        )

if __name__ == "__main__":
    # Test hyperparameter validation
    try:
        hyperparams = get_task3_hyperparams()
        print("✅ Task 3 hyperparameters validation passed!")
        print_hyperparams_summary()
        
        # Test phase learning rates
        head_lr, encoder_lr = get_phase_learning_rates(2)
        print(f"Phase 1 (epoch 2): head_lr={head_lr}, encoder_lr={encoder_lr}")
        
        head_lr, encoder_lr = get_phase_learning_rates(10)
        print(f"Phase 2 (epoch 10): head_lr={head_lr}, encoder_lr={encoder_lr}")
        
    except ValueError as e:
        print(f"❌ Task 3 hyperparameters validation failed: {e}")
        exit(1)

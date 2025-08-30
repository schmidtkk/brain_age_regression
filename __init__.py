"""
Task 3 - Brain Age Regression

This module provides a complete, compact implementation of Task 3 (Brain Age Regression)
with T1/T2 dual-modality support, 5-fold cross-validation, and consistent preprocessing.
"""

from .task3_config import (
    get_config,
    get_task3_config,  # Backward compatibility
    validate_config,
    normalize_age,
    denormalize_age,
    print_config_summary,
    # Legacy accessors (simplified)
    get_model_hyperparams,
    get_training_hyperparams,
    get_optimization_hyperparams,
    get_data_processing_hyperparams
)

from .preprocessing import (
    Task3Dataset,
    create_data_loader,
    discover_subjects
)

from .model import (
    Task3FusionModel,
    create_task3_fusion_model,
    create_model_with_pretrained_weights
)

from .training import (
    Task3LightningModule,
    train_kfold_cv,
    create_kfold_split,
    WarmupCosineLinearScheduler
)

from .inference_util import (
    InferenceConfig,
    load_trained_model,
    run_inference_batch,
    postprocess_predictions,
    save_results
)

__all__ = [
    # Configuration (simplified)
    "get_config",
    "get_task3_config",
    "validate_config", 
    "normalize_age",
    "denormalize_age",
    "print_config_summary",
    # Legacy accessors
    "get_model_hyperparams",
    "get_training_hyperparams",
    "get_optimization_hyperparams",
    "get_data_processing_hyperparams",

    # Data processing
    "Task3Dataset",
    "create_data_loader",
    "discover_subjects",

    # Model
    "Task3FusionModel",
    "create_task3_fusion_model",
    "create_model_with_pretrained_weights",

    # Training
    "Task3LightningModule",
    "train_kfold_cv",
    "create_kfold_split",
    "WarmupCosineLinearScheduler",

    # Inference
    "InferenceConfig",
    "load_trained_model",
    "run_inference_batch",
    "postprocess_predictions",
    "save_results",
]

__version__ = "1.0.0"
__author__ = "FOMO Task 3 Refactoring Team"
__description__ = "Compact Task 3 implementation for Brain Age Regression"

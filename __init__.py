"""
Task 3 - Brain Age Regression

This module provides a complete, compact implementation of Task 3 (Brain Age Regression)
with T1/T2 dual-modality support, 5-fold cross-validation, and consistent preprocessing.
"""

from task3_config import (
    get_task3_config,
    get_model_hyperparams,
    get_training_hyperparams,
    get_data_processing_hyperparams,
    print_task3_config_summary
)

from .preprocessing import (
    Task3Dataset,
    create_data_loader,
    load_nifti_pair,
    preprocess_for_inference,
    discover_subjects
)

from .model import (
    Task3FusionModel,
    create_task3_fusion_model,
    create_model_with_pretrained_weights,
    model_summary
)

from .training import (
    Task3LightningModule,
    train_kfold_cv,
    create_kfold_split
)

from .inference_util import (
    InferenceConfig,
    load_trained_model,
    run_inference_batch,
    postprocess_predictions,
    save_results,
    run_inference_on_directory
)

__all__ = [
    # Configuration
    "get_task3_config",
    "get_model_hyperparams",
    "get_training_hyperparams",
    "get_data_processing_hyperparams",
    "print_task3_config_summary",

    # Data processing
    "Task3Dataset",
    "create_data_loader",
    "load_nifti_pair",
    "preprocess_for_inference",
    "discover_subjects",

    # Model
    "Task3FusionModel",
    "create_task3_fusion_model",
    "create_model_with_pretrained_weights",
    "model_summary",

    # Training
    "Task3LightningModule",
    "train_kfold_cv",
    "create_kfold_split",

    # Inference
    "InferenceConfig",
    "load_trained_model",
    "run_inference_batch",
    "postprocess_predictions",
    "save_results",
    "run_inference_on_directory",
]

__version__ = "1.0.0"
__author__ = "FOMO Task 3 Refactoring Team"
__description__ = "Compact Task 3 implementation for Brain Age Regression"

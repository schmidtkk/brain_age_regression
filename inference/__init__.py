"""
Task 3 Inference Module

This module provides inference capabilities for Task 3 (Brain Age Regression)
supporting both .npy (training) and .nii.gz (deployment) input formats.

Main Components:
- inference_utils: Core inference utilities and preprocessing
- run_inference: Main inference script for batch processing
"""

from .inference_utils import (
    load_nifti_pair,
    preprocess_for_inference,
    load_trained_model,
    run_inference_batch,
    postprocess_predictions,
    save_results,
    InferenceConfig,
    discover_nifti_subjects,
    run_inference_on_directory,
    create_inference_package,
)

__all__ = [
    "load_nifti_pair",
    "preprocess_for_inference",
    "load_trained_model",
    "run_inference_batch",
    "postprocess_predictions",
    "save_results",
    "InferenceConfig",
    "discover_nifti_subjects",
    "run_inference_on_directory",
    "create_inference_package",
]

# Version information
__version__ = "1.0.0"
__author__ = "FOMO Task 3 Team"
__description__ = "Task 3 inference system for brain age regression"
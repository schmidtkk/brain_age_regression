"""
Task 3 Data Module

This module provides data loading and management for Task 3 (Brain Age Regression)
with support for both .npy and .nii.gz input formats.

Main Components:
- Task3Dataset: Dual-modality T1/T2 dataset
- Task3DataModule: PyTorch Lightning DataModule with k-fold support
- Factory functions for easy creation
"""

from .task3_dataset import (
    Task3Dataset,
    create_task3_dataset,
)

from .task3_datamodule import (
    Task3DataModule,
    create_task3_datamodule,
)

__all__ = [
    "Task3Dataset",
    "create_task3_dataset",
    "Task3DataModule", 
    "create_task3_datamodule",
]

# Version information
__version__ = "1.0.0"
__author__ = "FOMO Task 3 Refactoring Team"
__description__ = "Task 3 data loading and management"

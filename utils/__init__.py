"""
Task 3 Utilities Module

This module provides enhanced utilities for Task 3 (Brain Age Regression)
including k-fold cross-validation and test-time augmentation.

Main Components:
- Task3KFoldManager: Enhanced k-fold with age stratification
- Task3TTAManager: TTA aligned with Yucca basic preset
- Factory functions for easy creation
"""

from .kfold_utils import (
    Task3KFoldManager,
    create_task3_kfold_manager,
)

from .tta_utils import (
    Task3TTAManager,
    create_task3_tta_manager,
)

__all__ = [
    "Task3KFoldManager",
    "create_task3_kfold_manager",
    "Task3TTAManager",
    "create_task3_tta_manager",
]

# Version information
__version__ = "1.0.0"
__author__ = "FOMO Task 3 Refactoring Team"
__description__ = "Task 3 k-fold and TTA utilities"

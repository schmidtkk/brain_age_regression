"""
Task 3 Models Module

This module provides the hard-coded Task 3 fusion model that eliminates
dynamic loading and implements a static T1/T2 dual-modality architecture.

Main Components:
- Task3FusionModel: Hard-coded fusion model for brain age regression
- Factory functions for easy model creation
"""

from .task3_fusion_model import (
    Task3FusionModel,
    create_task3_fusion_model,
)

__all__ = [
    "Task3FusionModel",
    "create_task3_fusion_model",
]

# Version information
__version__ = "1.0.0"
__author__ = "FOMO Task 3 Refactoring Team"
__description__ = "Hard-coded Task 3 fusion models"

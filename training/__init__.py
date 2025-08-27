"""
Task 3 Training Module

This module provides training components for Task 3 (Brain Age Regression)
including the trainer, callbacks, and logging utilities.

Main Components:
- Task3Trainer: Simplified training pipeline
- Training callbacks and logging
- Factory functions for easy creation
"""

from .task3_trainer import (
    Task3Trainer,
    create_task3_trainer,
    create_task3_callbacks,
    create_task3_logger,
)

__all__ = [
    "Task3Trainer",
    "create_task3_trainer",
    "create_task3_callbacks",
    "create_task3_logger",
]

# Version information
__version__ = "1.0.0"
__author__ = "FOMO Task 3 Refactoring Team"
__description__ = "Task 3 training pipeline"

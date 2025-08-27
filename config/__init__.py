"""
Task 3 Configuration Module

This module provides simplified, static configuration for Task 3 (Brain Age Regression)
that eliminates the complex dynamic parameters from the original implementation.

Main Components:
- task3_config: Simplified task configuration
- hyperparameters: Fixed training hyperparameters
- Validation functions for configuration integrity
"""

from .task3_config import (
    TASK3_CONFIG,
    validate_task3_config,
    get_task3_config,
    print_task3_config_summary,
)

from .hyperparameters import (
    TASK3_HYPERPARAMS,
    validate_hyperparameters,
    get_task3_hyperparams,
    print_hyperparams_summary,
    get_phase_learning_rates,
)

__all__ = [
    # Configuration
    "TASK3_CONFIG",
    "validate_task3_config", 
    "get_task3_config",
    "print_task3_config_summary",
    
    # Hyperparameters
    "TASK3_HYPERPARAMS",
    "validate_hyperparameters",
    "get_task3_hyperparams", 
    "print_hyperparams_summary",
    "get_phase_learning_rates",
]

# Version information
__version__ = "1.0.0"
__author__ = "FOMO Task 3 Refactoring Team"
__description__ = "Simplified Task 3 configuration and hyperparameters"

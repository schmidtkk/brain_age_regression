#!/usr/bin/env python3
"""
Configuration adapter to handle mismatch between saved experiment configs and model expectations.

This module resolves the critical issue where saved experiment_config.json files use a flat structure
but the model constructor expects a nested structure from get_model_hyperparams().
"""

import json
from typing import Dict, Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def adapt_experiment_config_for_model(exp_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert saved experiment config to expected model config structure.
    
    Args:
        exp_config: Flat experiment configuration (from experiment_config.json)
        
    Returns:
        Dict with nested structure expected by Task3FusionModel constructor
        
    Raises:
        KeyError: If required configuration keys are missing
        ValueError: If configuration values are invalid
    """
    
    # Handle nested experiment config structure (if config is nested under 'config' key)
    if 'config' in exp_config:
        config_data = exp_config['config']
    else:
        config_data = exp_config
        
    # Required keys for model initialization
    required_keys = [
        'patch_size', 'target_spacing', 'age_mean', 'age_std',
        'use_single_modality', 'single_modality'
    ]
    
    # Check for required keys
    missing_keys = [key for key in required_keys if key not in config_data]
    if missing_keys:
        raise KeyError(f"Missing required configuration keys: {missing_keys}")
    
    # Build adapted configuration
    adapted_config = {
        # Core model parameters
        'patch_size': config_data['patch_size'],
        'target_spacing': config_data['target_spacing'],
        'age_mean': config_data['age_mean'],
        'age_std': config_data['age_std'],
        'use_single_modality': config_data['use_single_modality'],
        'single_modality': config_data['single_modality'],
        
        # UNet-XL parameters
        'starting_filters': config_data.get('starting_filters', 64),
        'max_filters': config_data.get('max_filters', 1024),
        'depth': config_data.get('depth', 5),
        'conv_kernel_size': config_data.get('conv_kernel_size', 3),
        'pool_kernel_size': config_data.get('pool_kernel_size', 2),
        'dropout_rate': config_data.get('dropout_rate', 0.1),
        
        # Attention fusion parameters
        'attention_heads': config_data.get('attention_heads', 8),
        'attention_dropout': config_data.get('attention_dropout', 0.1),
        'fusion_channels': config_data.get('fusion_channels', 512),
        'attention_type': config_data.get('attention_type', 'cross'),
        'use_gamma': config_data.get('use_gamma', True),
        'use_null_token': config_data.get('use_null_token', True),
        
        # Regression head parameters
        'regression_hidden_layers': config_data.get('regression_hidden_layers', [512, 256, 128]),
        'regression_dropout_rate': config_data.get('regression_dropout_rate', 0.3),
        
        # Training parameters (often needed for normalization)
        'batch_size': config_data.get('batch_size', 2),
        'learning_rate': config_data.get('learning_rate', 1e-4),
        'epochs': config_data.get('epochs', 100),
    }
    
    # Validate critical parameters
    if adapted_config['use_single_modality']:
        valid_modalities = ['T1', 'T2']
        if adapted_config['single_modality'] not in valid_modalities:
            raise ValueError(f"Invalid single_modality: {adapted_config['single_modality']}. "
                           f"Must be one of {valid_modalities}")
    
    return adapted_config


def load_experiment_config_with_adapter(config_path: Path) -> Dict[str, Any]:
    """
    Load and adapt experiment configuration for model loading.
    
    Args:
        config_path: Path to experiment_config.json file
        
    Returns:
        Adapted configuration ready for model initialization
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        json.JSONDecodeError: If config file is invalid JSON
        KeyError: If required configuration keys are missing
    """
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    logger.info(f"Loading experiment configuration from: {config_path}")
    
    with open(config_path, 'r') as f:
        exp_config = json.load(f)
    
    adapted_config = adapt_experiment_config_for_model(exp_config)
    
    logger.info("Successfully adapted experiment configuration for model loading")
    
    return adapted_config


def find_experiment_config(checkpoint_path: Path) -> Path:
    """
    Find experiment_config.json file associated with a checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint file
        
    Returns:
        Path to experiment_config.json file
        
    Raises:
        FileNotFoundError: If experiment config cannot be found
    """
    
    # Try different relative locations
    search_paths = [
        # Same directory as checkpoint
        checkpoint_path.parent / "experiment_config.json",
        # Fold directory level
        checkpoint_path.parent.parent / "experiment_config.json", 
        # Experiment root level (2 levels up from checkpoints)
        checkpoint_path.parent.parent.parent / "experiment_config.json",
        # K-fold root level (3 levels up from checkpoints)
        checkpoint_path.parent.parent.parent.parent / "experiment_config.json",
        # K-fold root level (4 levels up from checkpoints - for nested checkpoint structure)
        checkpoint_path.parent.parent.parent.parent.parent / "experiment_config.json",
    ]
    
    for config_path in search_paths:
        if config_path.exists():
            logger.info(f"Found experiment config at: {config_path}")
            return config_path
    
    raise FileNotFoundError(f"Could not find experiment_config.json for checkpoint: {checkpoint_path}")


def load_model_config_from_checkpoint_path(checkpoint_path: Path) -> Dict[str, Any]:
    """
    Complete workflow to load and adapt model config from checkpoint path.
    
    Args:
        checkpoint_path: Path to model checkpoint file
        
    Returns:
        Adapted configuration ready for model initialization
    """
    
    # Find experiment config
    config_path = find_experiment_config(checkpoint_path)
    
    # Load and adapt config
    adapted_config = load_experiment_config_with_adapter(config_path)
    
    return adapted_config


# Convenience function for easy integration
def get_model_config_for_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """
    Get model configuration from checkpoint path (string version for convenience).
    
    Args:
        checkpoint_path: String path to model checkpoint file
        
    Returns:
        Adapted configuration ready for model initialization
    """
    return load_model_config_from_checkpoint_path(Path(checkpoint_path))


if __name__ == "__main__":
    # Test the adapter with a known checkpoint
    import sys
    
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
        try:
            config = get_model_config_for_checkpoint(checkpoint_path)
            print("Successfully loaded and adapted configuration:")
            print(json.dumps(config, indent=2))
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Usage: python config_adapter.py <checkpoint_path>")

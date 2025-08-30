"""
Configuration validation utilities to replace dangerous dict.get() usage.
"""

import logging
from typing import Any, Dict, List, Optional, Type
from pathlib import Path

logger = logging.getLogger(__name__)

class ConfigValidationError(Exception):
    """Raised when configuration validation fails."""
    pass

class ConfigValidator:
    """Helper class for safe configuration access with validation."""
    
    def __init__(self, config: Dict[str, Any], config_name: str = "config"):
        """
        Initialize validator with configuration dictionary.
        
        Args:
            config: Configuration dictionary to validate
            config_name: Name of config for error messages
        """
        self.config = config
        self.config_name = config_name
        self.warnings: List[str] = []
    
    def require_key(self, key: str, expected_type: Optional[Type] = None) -> Any:
        """
        Get required configuration key, raise error if missing.
        
        Args:
            key: Configuration key to retrieve
            expected_type: Expected type for validation
            
        Returns:
            Configuration value
            
        Raises:
            ConfigValidationError: If key is missing or wrong type
        """
        if key not in self.config:
            raise ConfigValidationError(
                f"Missing required key '{key}' in {self.config_name}. "
                f"Available keys: {list(self.config.keys())}"
            )
        
        value = self.config[key]
        
        if expected_type is not None and not isinstance(value, expected_type):
            raise ConfigValidationError(
                f"Key '{key}' in {self.config_name} has type {type(value).__name__}, "
                f"expected {expected_type.__name__}. Value: {value}"
            )
        
        return value
    
    def get_with_fallback(self, key: str, fallback: Any, expected_type: Optional[Type] = None, 
                         warn_on_fallback: bool = True) -> Any:
        """
        Get configuration key with explicit fallback and optional warning.
        
        Args:
            key: Configuration key to retrieve  
            fallback: Fallback value if key is missing
            expected_type: Expected type for validation
            warn_on_fallback: Whether to log warning when using fallback
            
        Returns:
            Configuration value or fallback
        """
        if key not in self.config:
            if warn_on_fallback:
                warning = f"Using fallback value for missing key '{key}' in {self.config_name}: {fallback}"
                logger.warning(warning)
                self.warnings.append(warning)
            return fallback
        
        value = self.config[key]
        
        if expected_type is not None and not isinstance(value, expected_type):
            if warn_on_fallback:
                warning = (f"Key '{key}' in {self.config_name} has wrong type {type(value).__name__}, "
                          f"expected {expected_type.__name__}. Using fallback: {fallback}")
                logger.warning(warning)
                self.warnings.append(warning)
            return fallback
        
        return value
    
    def require_nested(self, *keys: str, expected_type: Optional[Type] = None) -> Any:
        """
        Get required nested configuration key.
        
        Args:
            keys: Nested keys to traverse (e.g., 'model', 'architecture')
            expected_type: Expected type for final value
            
        Returns:
            Nested configuration value
            
        Raises:
            ConfigValidationError: If any key in path is missing
        """
        current = self.config
        path = []
        
        for key in keys:
            path.append(key)
            if not isinstance(current, dict):
                raise ConfigValidationError(
                    f"Cannot access key '{key}' in {self.config_name} at path {' -> '.join(path[:-1])}: "
                    f"parent is {type(current).__name__}, not dict"
                )
            
            if key not in current:
                raise ConfigValidationError(
                    f"Missing required nested key '{' -> '.join(path)}' in {self.config_name}. "
                    f"Available keys at this level: {list(current.keys())}"
                )
            
            current = current[key]
        
        if expected_type is not None and not isinstance(current, expected_type):
            raise ConfigValidationError(
                f"Nested key '{' -> '.join(path)}' in {self.config_name} has type {type(current).__name__}, "
                f"expected {expected_type.__name__}. Value: {current}"
            )
        
        return current
    
    def validate_monai_config(self) -> Dict[str, Any]:
        """
        Validate MONAI configuration with required fields.
        
        Returns:
            Validated MONAI configuration
            
        Raises:
            ConfigValidationError: If validation fails
        """
        # In the new flat config structure, MONAI params are at top level
        # Validate required MONAI fields directly from main config
        target_spacing = self.require_key("target_spacing", (list, tuple))
        patch_size = self.require_key("patch_size", (list, tuple))
        
        # Validate dimensions
        if len(target_spacing) != 3:
            raise ConfigValidationError(
                f"target_spacing must have 3 values, got {len(target_spacing)}: {target_spacing}"
            )
        
        if len(patch_size) != 3:
            raise ConfigValidationError(
                f"patch_size must have 3 values, got {len(patch_size)}: {patch_size}"
            )
        
        return {
            "target_spacing": tuple(target_spacing),
            "patch_size": tuple(patch_size)
        }
    
    def get_warnings(self) -> List[str]:
        """Get list of configuration warnings."""
        return self.warnings.copy()
    
    def log_all_warnings(self):
        """Log all accumulated warnings."""
        for warning in self.warnings:
            logger.warning(warning)


# Convenience functions for common patterns
def require_config_key(config: Dict[str, Any], key: str, config_name: str = "config") -> Any:
    """Quick helper to require a single config key."""
    validator = ConfigValidator(config, config_name)
    return validator.require_key(key)

def safe_config_get(config: Dict[str, Any], key: str, fallback: Any, 
                   config_name: str = "config", warn: bool = True) -> Any:
    """Quick helper for safe config access with explicit fallback."""
    validator = ConfigValidator(config, config_name)
    return validator.get_with_fallback(key, fallback, warn_on_fallback=warn)

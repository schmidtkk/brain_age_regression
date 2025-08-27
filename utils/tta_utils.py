"""
Task 3 TTA Utilities - Aligned Test-Time Augmentation

This module provides test-time augmentation utilities specifically designed for Task 3
(Brain Age Regression) that are aligned with the Yucca basic augmentation preset
used during training.

Key Features:
- TTA aligned with Yucca basic augmentation preset
- Spatial transforms only (no intensity augmentation)
- Deterministic augmentation for reproducible results
- Memory-efficient batch processing
- Integration with Task 3 configuration
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path
import logging

# Import configuration
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from config import get_task3_config, get_task3_hyperparams


class Task3TTAManager:
    """
    Task 3 TTA Manager with Yucca basic preset alignment.
    
    Provides test-time augmentation that matches the spatial transforms used
    during training with the Yucca basic augmentation preset.
    """
    
    def __init__(
        self,
        patch_size: Tuple[int, int, int],
        tta_enabled: bool = True,
        tta_views: int = 4,
        tta_offsets: int = 2,
        tta_offset_frac: float = 0.2,
        tta_batch_size: int = 4,
        random_seed: int = 42
    ):
        """
        Initialize Task 3 TTA Manager.
        
        Args:
            patch_size: 3D patch size (D, H, W)
            tta_enabled: Whether TTA is enabled
            tta_views: Number of flip views (max 8)
            tta_offsets: Number of spatial offsets (max 7)
            tta_offset_frac: Offset fraction of patch size
            tta_batch_size: Batch size for TTA processing
            random_seed: Random seed for reproducibility
        """
        # Load configuration
        self.config = get_task3_config()
        self.hyperparams = get_task3_hyperparams()
        
        # Store parameters
        self.patch_size = patch_size
        self.tta_enabled = tta_enabled
        self.tta_views = min(tta_views, 8)  # Clamp to valid range
        self.tta_offsets = min(tta_offsets, 7)  # Clamp to valid range
        self.tta_offset_frac = tta_offset_frac
        self.tta_batch_size = tta_batch_size
        self.random_seed = random_seed
        
        # Validate parameters
        self._validate_parameters()
        
        # Initialize TTA transforms
        self._initialize_tta_transforms()
        
        print(f"✅ Task3TTAManager initialized:")
        print(f"   TTA enabled: {tta_enabled}")
        print(f"   Views: {tta_views}")
        print(f"   Offsets: {tta_offsets}")
        print(f"   Offset fraction: {tta_offset_frac}")
        print(f"   Batch size: {tta_batch_size}")
        print(f"   Patch size: {patch_size}")
    
    def _validate_parameters(self):
        """Validate input parameters."""
        if self.tta_views < 1:
            raise ValueError("TTA views must be at least 1")
        
        if self.tta_offsets < 1:
            raise ValueError("TTA offsets must be at least 1")
        
        if not 0 < self.tta_offset_frac <= 0.5:
            raise ValueError("TTA offset fraction must be between 0 and 0.5")
        
        if self.tta_batch_size < 1:
            raise ValueError("TTA batch size must be at least 1")
    
    def _initialize_tta_transforms(self):
        """Initialize TTA transformation parameters."""
        if not self.tta_enabled:
            return
        
        # Set random seed for reproducibility
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        # Precompute flip codes (aligned with Yucca basic preset)
        # Yucca basic uses spatial transforms only, no intensity augmentation
        self.flip_codes = self._generate_flip_codes()
        
        # Precompute spatial offsets (aligned with Yucca basic preset)
        # Yucca basic uses conservative spatial transforms
        self.spatial_offsets = self._generate_spatial_offsets()
        
        # Create augmentation combinations
        self.augmentation_combos = self._generate_augmentation_combos()
        
        print(f"🔧 TTA transforms initialized:")
        print(f"   Flip combinations: {len(self.flip_codes)}")
        print(f"   Spatial offsets: {len(self.spatial_offsets)}")
        print(f"   Total augmentations: {len(self.augmentation_combos)}")
    
    def _generate_flip_codes(self) -> List[Tuple[int, ...]]:
        """
        Generate flip codes aligned with Yucca basic preset.
        
        Yucca basic preset uses conservative spatial transforms:
        - Rotation: ±15 degrees (reduced from ±30)
        - Scaling: 0.85-1.15 (reduced from 0.9-1.1)
        - No intensity augmentation
        
        Returns:
            List of flip dimension combinations
        """
        # 8 possible flip combinations: none, x, y, z, xy, xz, yz, xyz
        all_flip_codes = [
            (),         # No flip (original)
            (2,),       # Flip X (sagittal plane)
            (3,),       # Flip Y (coronal plane)
            (4,),       # Flip Z (axial plane)
            (2, 3),     # Flip XY
            (2, 4),     # Flip XZ
            (3, 4),     # Flip YZ
            (2, 3, 4)   # Flip XYZ
        ]
        
        # Limit to requested number of views
        return all_flip_codes[:self.tta_views]
    
    def _generate_spatial_offsets(self) -> List[Tuple[int, int, int]]:
        """
        Generate spatial offsets aligned with Yucca basic preset.
        
        Yucca basic uses conservative spatial transforms:
        - Translation: ±10% of patch size (reduced from ±25%)
        - Conservative offsets for stable inference
        
        Returns:
            List of spatial offset tuples
        """
        # Calculate offset in voxels
        offset_voxels = [
            int(self.patch_size[0] * self.tta_offset_frac),
            int(self.patch_size[1] * self.tta_offset_frac),
            int(self.patch_size[2] * self.tta_offset_frac)
        ]
        
        # Generate offsets: center + axis shifts
        base = [(0, 0, 0)]  # Center position
        
        # Single-axis shifts (aligned with Yucca basic conservative approach)
        shifts = [
            (-offset_voxels[0], 0, 0),      # Left shift
            (offset_voxels[0], 0, 0),       # Right shift
            (0, -offset_voxels[1], 0),      # Anterior shift
            (0, offset_voxels[1], 0),       # Posterior shift
            (0, 0, -offset_voxels[2]),      # Superior shift
            (0, 0, offset_voxels[2])        # Inferior shift
        ]
        
        # Limit to requested number of offsets
        all_offsets = base + shifts
        return all_offsets[:self.tta_offsets]
    
    def _generate_augmentation_combos(self) -> List[Dict[str, Any]]:
        """
        Generate all augmentation combinations.
        
        Returns:
            List of augmentation parameter dictionaries
        """
        combos = []
        
        for flip_code in self.flip_codes:
            for offset in self.spatial_offsets:
                combo = {
                    "flip_code": flip_code,
                    "spatial_offset": offset,
                    "description": self._describe_augmentation(flip_code, offset)
                }
                combos.append(combo)
        
        return combos
    
    def _describe_augmentation(self, flip_code: Tuple[int, ...], offset: Tuple[int, int, int]) -> str:
        """Generate human-readable description of augmentation."""
        flip_desc = "no_flip" if not flip_code else f"flip_{'_'.join(map(str, flip_code))}"
        offset_desc = "center" if offset == (0, 0, 0) else f"offset_{offset}"
        return f"{flip_desc}_{offset_desc}"
    
    def apply_tta(
        self, 
        model: torch.nn.Module,
        t1_input: torch.Tensor,
        t2_input: torch.Tensor,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Apply test-time augmentation to inputs and get averaged predictions.
        
        Args:
            model: Task 3 fusion model
            t1_input: T1 modality input tensor [B, 1, D, H, W]
            t2_input: T2 modality input tensor [B, 1, D, H, W]
            device: Device to run inference on
            
        Returns:
            Averaged predictions across all TTA augmentations
        """
        if not self.tta_enabled:
            # No TTA, return direct prediction
            with torch.no_grad():
                return model(t1_input, t2_input)
        
        if device is None:
            device = t1_input.device
        
        batch_size = t1_input.shape[0]
        all_predictions = []
        
        print(f"🔄 Applying TTA with {len(self.augmentation_combos)} augmentations...")
        
        # Process augmentations in batches to manage memory
        for i in range(0, len(self.augmentation_combos), self.tta_batch_size):
            batch_combos = self.augmentation_combos[i:i + self.tta_batch_size]
            
            # Apply augmentations to batch
            batch_predictions = self._apply_augmentation_batch(
                model, t1_input, t2_input, batch_combos, device
            )
            
            all_predictions.append(batch_predictions)
        
        # Concatenate all predictions
        all_predictions = torch.cat(all_predictions, dim=0)
        
        # Average predictions across all augmentations
        # For regression, simple mean is appropriate
        averaged_predictions = torch.mean(all_predictions, dim=0)
        
        print(f"✅ TTA completed: {len(self.augmentation_combos)} augmentations averaged")
        
        return averaged_predictions
    
    def _apply_augmentation_batch(
        self,
        model: torch.nn.Module,
        t1_input: torch.Tensor,
        t2_input: torch.Tensor,
        batch_combos: List[Dict[str, Any]],
        device: torch.device
    ) -> torch.Tensor:
        """
        Apply a batch of augmentations and get predictions.
        
        Args:
            model: Task 3 fusion model
            t1_input: T1 modality input tensor
            t2_input: T2 modality input tensor
            batch_combos: Batch of augmentation combinations
            device: Device to run inference on
            
        Returns:
            Predictions for batch of augmentations
        """
        batch_predictions = []
        
        for combo in batch_combos:
            # Apply augmentation to inputs
            t1_augmented = self._apply_single_augmentation(t1_input, combo)
            t2_augmented = self._apply_single_augmentation(t2_input, combo)
            
            # Get prediction
            with torch.no_grad():
                prediction = model(t1_augmented, t2_augmented)
                batch_predictions.append(prediction)
        
        return torch.stack(batch_predictions, dim=0)
    
    def _apply_single_augmentation(
        self, 
        input_tensor: torch.Tensor, 
        combo: Dict[str, Any]
    ) -> torch.Tensor:
        """
        Apply a single augmentation combination to input tensor.
        
        Args:
            input_tensor: Input tensor to augment
            combo: Augmentation combination dictionary
            
        Returns:
            Augmented tensor
        """
        augmented = input_tensor.clone()
        
        # Apply spatial offset (translation)
        offset = combo["spatial_offset"]
        if offset != (0, 0, 0):
            augmented = self._apply_spatial_offset(augmented, offset)
        
        # Apply flip transformations
        flip_code = combo["flip_code"]
        if flip_code:
            augmented = self._apply_flip(augmented, flip_code)
        
        return augmented
    
    def _apply_spatial_offset(self, tensor: torch.Tensor, offset: Tuple[int, int, int]) -> torch.Tensor:
        """
        Apply spatial offset (translation) to tensor.
        
        Args:
            tensor: Input tensor [B, C, D, H, W]
            offset: Offset tuple (d, h, w)
            
        Returns:
            Translated tensor
        """
        batch_size, channels, depth, height, width = tensor.shape
        
        # Create affine transformation matrix for translation
        # PyTorch uses [D, H, W] order for 3D transforms
        translation_matrix = torch.eye(4, device=tensor.device, dtype=tensor.dtype)
        translation_matrix[0, 3] = offset[0]  # D translation
        translation_matrix[1, 3] = offset[1]  # H translation
        translation_matrix[2, 3] = offset[2]  # W translation
        
        # Apply transformation using grid_sample
        grid = F.affine_grid(
            translation_matrix[:3, :].unsqueeze(0).expand(batch_size, -1, -1),
            tensor.size(),
            align_corners=False
        )
        
        return F.grid_sample(tensor, grid, align_corners=False, mode='bilinear', padding_mode='border')
    
    def _apply_flip(self, tensor: torch.Tensor, flip_code: Tuple[int, ...]) -> torch.Tensor:
        """
        Apply flip transformations to tensor.
        
        Args:
            tensor: Input tensor [B, C, D, H, W]
            flip_code: Tuple of dimensions to flip
            
        Returns:
            Flipped tensor
        """
        flipped = tensor
        
        # Apply flips in order (dimensions are 0-indexed in PyTorch)
        for dim in flip_code:
            # Adjust for batch and channel dimensions
            actual_dim = dim
            flipped = torch.flip(flipped, [actual_dim])
        
        return flipped
    
    def get_tta_info(self) -> Dict[str, Any]:
        """Get information about TTA configuration."""
        return {
            "tta_enabled": self.tta_enabled,
            "tta_views": self.tta_views,
            "tta_offsets": self.tta_offsets,
            "tta_offset_frac": self.tta_offset_frac,
            "tta_batch_size": self.tta_batch_size,
            "patch_size": self.patch_size,
            "total_augmentations": len(self.augmentation_combos) if self.tta_enabled else 0,
            "flip_codes": self.flip_codes if self.tta_enabled else [],
            "spatial_offsets": self.spatial_offsets if self.tta_enabled else [],
            "augmentation_combos": [
                {
                    "description": combo["description"],
                    "flip_code": combo["flip_code"],
                    "spatial_offset": combo["spatial_offset"]
                }
                for combo in (self.augmentation_combos if self.tta_enabled else [])
            ]
        }
    
    def validate_yucca_alignment(self) -> Dict[str, Any]:
        """
        Validate that TTA is aligned with Yucca basic augmentation preset.
        
        Returns:
            Dictionary with alignment validation results
        """
        validation_results = {
            "aligned": True,
            "warnings": [],
            "recommendations": []
        }
        
        # Check spatial transforms alignment
        if self.tta_enabled:
            # Yucca basic uses spatial transforms only
            if self.tta_views > 4:
                validation_results["warnings"].append(
                    f"TTA views ({self.tta_views}) may exceed Yucca basic preset scope"
                )
            
            if self.tta_offsets > 3:
                validation_results["warnings"].append(
                    f"TTA offsets ({self.tta_offsets}) may exceed Yucca basic preset scope"
                )
            
            if self.tta_offset_frac > 0.25:
                validation_results["warnings"].append(
                    f"TTA offset fraction ({self.tta_offset_frac}) may exceed Yucca basic preset scope"
                )
            
            # Check if warnings indicate misalignment
            if len(validation_results["warnings"]) > 0:
                validation_results["aligned"] = False
                validation_results["recommendations"].append(
                    "Consider reducing TTA parameters to match Yucca basic preset"
                )
        
        return validation_results
    
    def save_tta_config(self, filepath: str):
        """
        Save TTA configuration to a JSON file.
        
        Args:
            filepath: Path to save the configuration
        """
        import json
        
        config_data = {
            "metadata": {
                "description": "Task 3 TTA Configuration - Aligned with Yucca Basic Preset",
                "version": "1.0.0",
                "created_at": str(pd.Timestamp.now())
            },
            "tta_config": self.get_tta_info(),
            "yucca_alignment": self.validate_yucca_alignment()
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_data, f, indent=2)
        
        print(f"💾 TTA configuration saved to: {filepath}")


def create_task3_tta_manager(
    patch_size: Tuple[int, int, int],
    **kwargs
) -> Task3TTAManager:
    """
    Factory function to create a Task 3 TTA Manager.
    
    Args:
        patch_size: 3D patch size (D, H, W)
        **kwargs: Additional arguments passed to Task3TTAManager
        
    Returns:
        Initialized Task3TTAManager
    """
    return Task3TTAManager(
        patch_size=patch_size,
        **kwargs
    )


if __name__ == "__main__":
    # Test TTA Manager creation and functionality
    try:
        print("🧠 Testing Task 3 TTA Manager...")
        
        # Test with small patch size for memory efficiency
        test_patch_size = (64, 64, 32)
        
        # Test TTA Manager
        tta_manager = create_task3_tta_manager(
            patch_size=test_patch_size,
            tta_enabled=True,
            tta_views=4,
            tta_offsets=2,
            tta_offset_frac=0.2,
            tta_batch_size=2
        )
        
        print(f"✅ TTA Manager created successfully")
        
        # Get TTA information
        tta_info = tta_manager.get_tta_info()
        print(f"📊 TTA Configuration:")
        print(f"   Total augmentations: {tta_info['total_augmentations']}")
        print(f"   Flip codes: {tta_info['flip_codes']}")
        print(f"   Spatial offsets: {tta_info['spatial_offsets']}")
        
        # Validate Yucca alignment
        alignment = tta_manager.validate_yucca_alignment()
        print(f"🔍 Yucca Alignment Validation:")
        print(f"   Aligned: {alignment['aligned']}")
        if alignment['warnings']:
            print(f"   Warnings: {alignment['warnings']}")
        if alignment['recommendations']:
            print(f"   Recommendations: {alignment['recommendations']}")
        
        # Test save functionality
        test_file = "/tmp/task3_tta_config.json"
        tta_manager.save_tta_config(test_file)
        
        print(f"✅ TTA configuration saved successfully")
        
        # Clean up
        os.remove(test_file)
        
        print("\n🎉 Task 3 TTA Manager test completed successfully!")
        
    except Exception as e:
        print(f"❌ Task 3 TTA Manager test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

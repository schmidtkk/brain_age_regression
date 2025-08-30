"""
Task 3 Model - Yucca UNet Integration

Integrated Yucca UNet blocks and layers for Task 3 (Brain Age Regression).
Uses original Yucca architecture with T1/T2 modalities.
Includes UNet-XL encoders, attention fusion, and regression head.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple, Literal
import logging
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from task3_config import get_task3_config, get_model_hyperparams

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Original Yucca Blocks and Layers Integration

class ConvDropoutNormNonlin(nn.Module):
    """
    Original Yucca ConvDropoutNormNonlin block - 3D Convolutional layers
    """

    def __init__(
        self,
        input_channels,
        output_channels,
        conv_op=nn.Conv3d,
        conv_kwargs={
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "dilation": 1,
            "bias": True,
        },
        norm_op=nn.BatchNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True, "momentum": 0.1},
        dropout_op=nn.Dropout3d,
        dropout_op_kwargs={"p": 0.0, "inplace": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
    ):
        super().__init__()

        self.nonlin_kwargs = nonlin_kwargs
        self.nonlin = nonlin
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_kwargs = conv_kwargs
        self.conv_op = conv_op
        self.norm_op = norm_op

        self.conv = self.conv_op(input_channels, output_channels, **self.conv_kwargs)

        if self.dropout_op is not None and self.dropout_op_kwargs["p"] is not None and self.dropout_op_kwargs["p"] > 0:
            self.dropout = self.dropout_op(**self.dropout_op_kwargs)
        else:
            self.dropout = None
        self.norm = self.norm_op(output_channels, **self.norm_op_kwargs)
        self.activation = self.nonlin(**self.nonlin_kwargs)

    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.activation(self.norm(x))


class DoubleConvDropoutNormNonlin(nn.Module):
    """
    Original Yucca DoubleConvDropoutNormNonlin block - Two consecutive conv blocks
    """

    def __init__(
        self,
        input_channels,
        output_channels,
        conv_op=nn.Conv3d,
        conv_kwargs={
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "dilation": 1,
            "bias": True,
        },
        norm_op=nn.BatchNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True, "momentum": 0.1},
        dropout_op=nn.Dropout3d,
        dropout_op_kwargs={"p": 0.0, "inplace": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
    ):
        super().__init__()

        self.nonlin_kwargs = nonlin_kwargs
        self.nonlin = nonlin
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_kwargs = conv_kwargs
        self.conv_op = conv_op
        self.norm_op = norm_op

        self.conv1 = ConvDropoutNormNonlin(
            input_channels,
            output_channels,
            self.conv_op,
            self.conv_kwargs,
            self.norm_op,
            self.norm_op_kwargs,
            self.dropout_op,
            self.dropout_op_kwargs,
            self.nonlin,
            self.nonlin_kwargs,
        )
        self.conv2 = ConvDropoutNormNonlin(
            output_channels,
            output_channels,
            self.conv_op,
            self.conv_kwargs,
            self.norm_op,
            self.norm_op_kwargs,
            self.dropout_op,
            self.dropout_op_kwargs,
            self.nonlin,
            self.nonlin_kwargs,
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    """Original Yucca DepthwiseSeparableConv layer"""

    def __init__(
        self,
        input_channels,
        output_channels,
        conv_op=nn.Conv3d,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        bias=True,
    ):
        super().__init__()
        self.depthconv = conv_op(
            input_channels,
            input_channels,
            kernel_size,
            groups=input_channels,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )
        self.pointwiseconv = conv_op(input_channels, output_channels, kernel_size=1)

    def forward(self, x):
        x = self.depthconv(x)
        x = self.pointwiseconv(x)
        return x


# Original Yucca UNet Encoder (Exact Reproduction)

class UNetEncoder(nn.Module):
    """
    Original Yucca UNetEncoder - exact reproduction for checkpoint compatibility
    """

    def __init__(
        self,
        input_channels: int,
        starting_filters: int = 64,
        conv_op=nn.Conv3d,
        conv_kwargs={
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "dilation": 1,
            "bias": True,
        },
        norm_op=nn.BatchNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True, "momentum": 0.1},
        dropout_op=nn.Dropout3d,
        dropout_op_kwargs={"p": 0.0, "inplace": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
        weightInitializer=None,
        basic_block=DoubleConvDropoutNormNonlin,
    ) -> None:
        super().__init__()

        # Task specific
        self.filters = starting_filters

        # Model parameters
        self.conv_op = conv_op
        self.conv_kwargs = conv_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.norm_op = norm_op
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.nonlin_kwargs = nonlin_kwargs
        self.nonlin = nonlin
        self.weightInitializer = weightInitializer
        self.basic_block = basic_block

        self.pool_op = nn.MaxPool3d

        self.in_conv = self.basic_block(
            input_channels=input_channels,
            output_channels=self.filters,
            conv_op=self.conv_op,
            conv_kwargs=self.conv_kwargs,
            norm_op=self.norm_op,
            norm_op_kwargs=self.norm_op_kwargs,
            dropout_op=self.dropout_op,
            dropout_op_kwargs=self.dropout_op_kwargs,
            nonlin=self.nonlin,
            nonlin_kwargs=self.nonlin_kwargs,
        )

        self.pool1 = self.pool_op(2)
        self.encoder_conv1 = self.basic_block(
            input_channels=self.filters,
            output_channels=self.filters * 2,
            conv_op=self.conv_op,
            conv_kwargs=self.conv_kwargs,
            norm_op=self.norm_op,
            norm_op_kwargs=self.norm_op_kwargs,
            dropout_op=self.dropout_op,
            dropout_op_kwargs=self.dropout_op_kwargs,
            nonlin=self.nonlin,
            nonlin_kwargs=self.nonlin_kwargs,
        )

        self.pool2 = self.pool_op(2)
        self.encoder_conv2 = self.basic_block(
            input_channels=self.filters * 2,
            output_channels=self.filters * 4,
            conv_op=self.conv_op,
            conv_kwargs=self.conv_kwargs,
            norm_op=self.norm_op,
            norm_op_kwargs=self.norm_op_kwargs,
            dropout_op=self.dropout_op,
            dropout_op_kwargs=self.dropout_op_kwargs,
            nonlin=self.nonlin,
            nonlin_kwargs=self.nonlin_kwargs,
        )

        self.pool3 = self.pool_op(2)
        self.encoder_conv3 = self.basic_block(
            input_channels=self.filters * 4,
            output_channels=self.filters * 8,
            conv_op=self.conv_op,
            conv_kwargs=self.conv_kwargs,
            norm_op=self.norm_op,
            norm_op_kwargs=self.norm_op_kwargs,
            dropout_op=self.dropout_op,
            dropout_op_kwargs=self.dropout_op_kwargs,
            nonlin=self.nonlin,
            nonlin_kwargs=self.nonlin_kwargs,
        )

        self.pool4 = self.pool_op(2)
        self.encoder_conv4 = self.basic_block(
            input_channels=self.filters * 8,
            output_channels=self.filters * 16,  # 1024 filters for compatibility
            conv_op=self.conv_op,
            conv_kwargs=self.conv_kwargs,
            norm_op=self.norm_op,
            norm_op_kwargs=self.norm_op_kwargs,
            dropout_op=self.dropout_op,
            dropout_op_kwargs=self.dropout_op_kwargs,
            nonlin=self.nonlin,
            nonlin_kwargs=self.nonlin_kwargs,
        )

        if self.weightInitializer is not None:
            logging.debug("UNetEncoder: initializing weights")
            self.apply(self.weightInitializer)

    def forward(self, x):
        x0 = self.in_conv(x)

        x1 = self.pool1(x0)
        x1 = self.encoder_conv1(x1)

        x2 = self.pool2(x1)
        x2 = self.encoder_conv2(x2)

        x3 = self.pool3(x2)
        x3 = self.encoder_conv3(x3)

        x4 = self.pool4(x3)
        x4 = self.encoder_conv4(x4)

        return [x0, x1, x2, x3, x4]



# UNet-XL Encoder

class UNetXLEncoder(nn.Module):
    """UNet-XL encoder using original Yucca UNet architecture."""

    def __init__(
        self,
        in_channels: int = 1,
        starting_filters: int = 64,
        depth: int = 5
    ):
        super().__init__()

        # Use the original Yucca UNetEncoder for perfect compatibility
        self.encoder = UNetEncoder(
            input_channels=in_channels,
            starting_filters=starting_filters,
            basic_block=DoubleConvDropoutNormNonlin
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward pass returning final features and skip connections."""
        # Get all encoder outputs [x0, x1, x2, x3, x4]
        encoder_outputs = self.encoder(x)

        # Return final features and skip connections (exclude the last skip)
        final_features = encoder_outputs[-1]  # x4 (bottleneck)
        skip_features = encoder_outputs[:-1]  # [x0, x1, x2, x3]

        return final_features, skip_features


# =============================================================================
# Attention Fusion Module
# =============================================================================

class Task3AttentionFusion3D(nn.Module):
    """
    Simplified attention-based fusion for T1/T2 brain MRI modalities.
    """

    def __init__(
        self,
        channels: int,
        use_gamma: bool = True,
        attention_type: str = "hybrid"
    ):
        super().__init__()
        self.channels = channels
        self.attention_type = attention_type
        self.num_modalities = 2  # Hard-coded for T1/T2

        # Pre-alignment components
        self.pre_gn = nn.GroupNorm(1, channels, affine=True)
        self.pre_proj = nn.Conv3d(channels, channels, kernel_size=1, bias=True)

        # Gamma scaling per modality
        self.use_gamma = use_gamma
        if self.use_gamma:
            self.gamma = nn.Parameter(torch.ones(self.num_modalities, channels))

        # Attention mechanism components
        if attention_type == "channel":
            self.attention_conv = nn.Conv3d(channels, 1, kernel_size=1, bias=True)
        elif attention_type == "spatial":
            self.attention_conv = nn.Conv3d(channels, 1, kernel_size=3, padding=1, bias=True)
        elif attention_type == "hybrid":
            self.channel_attention = nn.Conv3d(channels, 1, kernel_size=1, bias=True)
            self.spatial_attention = nn.Conv3d(channels, 1, kernel_size=3, padding=1, bias=True)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass for attention fusion.

        Args:
            x: Input tensor of shape (B, num_modalities * C, D, H, W)
            mask: Optional mask tensor of shape (B, num_modalities, D, H, W)

        Returns:
            Fused tensor of shape (B, C, D, H, W)
        """
        B, _, D, H, W = x.shape

        # Reshape to separate modalities: (B, num_modalities, C, D, H, W)
        x_modalities = x.view(B, self.num_modalities, self.channels, D, H, W)

        # Apply pre-alignment
        x_aligned = []
        for i in range(self.num_modalities):
            modality_feat = x_modalities[:, i]  # (B, C, D, H, W)
            aligned = self.pre_gn(modality_feat)
            aligned = self.pre_proj(aligned)
            x_aligned.append(aligned)

        x_aligned = torch.stack(x_aligned, dim=1)  # (B, num_modalities, C, D, H, W)

        # Apply gamma scaling if enabled
        if self.use_gamma:
            gamma_expanded = self.gamma.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            x_aligned = x_aligned * gamma_expanded

        # Compute attention weights
        if self.attention_type == "channel":
            attention_logits = self.attention_conv(x_aligned.view(B * self.num_modalities, self.channels, D, H, W))
            attention_logits = attention_logits.view(B, self.num_modalities, 1, D, H, W)
        elif self.attention_type == "spatial":
            attention_logits = self.attention_conv(x_aligned.view(B * self.num_modalities, self.channels, D, H, W))
            attention_logits = attention_logits.view(B, self.num_modalities, 1, D, H, W)
        elif self.attention_type == "hybrid":
            channel_attn = self.channel_attention(x_aligned.view(B * self.num_modalities, self.channels, D, H, W))
            spatial_attn = self.spatial_attention(x_aligned.view(B * self.num_modalities, self.channels, D, H, W))
            attention_logits = channel_attn + spatial_attn
            attention_logits = attention_logits.view(B, self.num_modalities, 1, D, H, W)

        # Apply softmax to get attention weights
        attention_weights = F.softmax(attention_logits, dim=1)

        # Apply mask if provided
        if mask is not None:
            mask_expanded = mask.unsqueeze(2)
            attention_weights = attention_weights * mask_expanded
            attention_weights = attention_weights / (attention_weights.sum(dim=1, keepdim=True) + 1e-8)

        # Apply attention weights to features
        weighted_features = x_aligned * attention_weights

        # Sum across modalities
        fused = weighted_features.sum(dim=1)

        return fused


# =============================================================================
# Regression Head
# =============================================================================

class RegressionHead(nn.Module):
    """Regression head for age prediction."""

    def __init__(self, in_channels: int, hidden_layers: List[int], dropout_rate: float = 0.2):
        super().__init__()

        layers = []
        current_channels = in_channels

        for hidden_channels in hidden_layers:
            layers.extend([
                nn.Linear(current_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            current_channels = hidden_channels

        # Final output layer
        layers.append(nn.Linear(current_channels, 1))

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through regression head."""
        # Global average pooling
        x = torch.mean(x, dim=[2, 3, 4])  # (B, C) -> (B, 1)
        return self.layers(x)


# =============================================================================
# Task 3 Fusion Model
# =============================================================================

class Task3FusionModel(nn.Module):
    """
    Task 3 fusion model for dual-modality T1/T2 brain age regression.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Task 3 fusion model.

        Args:
            config: Optional configuration dictionary
        """
        super().__init__()

        # Load configuration
        if config is None:
            config = get_task3_config()
        self.config = config

        # Extract parameters - handle both flat and nested config structures
        self.patch_size = config["patch_size"]
        self.target_spacing = config["target_spacing"]

        # Check if config has nested model_hyperparams structure or flat structure
        if "unet_xl" in config or "attention_fusion" in config or "regression_head" in config:
            # This is the nested structure from get_model_hyperparams()
            model_hyperparams = get_model_hyperparams()
            unet_params = model_hyperparams["unet_xl"]
            fusion_params = model_hyperparams["attention_fusion"]
            regression_params = model_hyperparams["regression_head"]
        else:
            # This is a flat structure (likely from saved experiment config)
            # Extract parameters directly from config, using saved values instead of defaults
            unet_params = {
                "starting_filters": config.get("starting_filters", 64),
                "max_filters": config.get("max_filters", 1024),
                "depth": config.get("depth", 5),
                "conv_kernel_size": config.get("conv_kernel_size", 3),
                "pool_kernel_size": config.get("pool_kernel_size", 2),
                "dropout_rate": config.get("dropout_rate", 0.1),
                "batch_norm": True,
                "group_norm": False,
            }
            fusion_params = {
                "attention_heads": config.get("attention_heads", 8),
                "attention_dropout": config.get("attention_dropout", 0.1),
                "fusion_channels": config.get("fusion_channels", 512),
                "attention_type": config.get("attention_type", "cross"),
                "use_gamma": config.get("use_gamma", True),
                "use_null_token": config.get("use_null_token", True),
            }
            regression_params = {
                "hidden_layers": config.get("regression_hidden_layers", [512, 256, 128]),
                "dropout_rate": config.get("regression_dropout_rate", 0.3),
                "activation": "relu",
                "output_activation": None,
            }

        # ========================================================================
        # ENCODER ARCHITECTURE
        # ========================================================================

        # Check if single modality mode
        self.use_single_modality = config["use_single_modality"]
        self.single_modality = config["single_modality"]

        if self.use_single_modality:
            # Single modality mode - only use specified modality
            if self.single_modality == "T2":
                self.t2_encoder = UNetXLEncoder(
                    in_channels=1,
                    starting_filters=unet_params["starting_filters"],
                    depth=unet_params["depth"]
                )
                self.t1_encoder = None
            elif self.single_modality == "T1":
                self.t1_encoder = UNetXLEncoder(
                    in_channels=1,
                    starting_filters=unet_params["starting_filters"],
                    depth=unet_params["depth"]
                )
                self.t2_encoder = None
        else:
            # Dual modality mode - use both encoders
            self.t1_encoder = UNetXLEncoder(
                in_channels=1,
                starting_filters=unet_params["starting_filters"],
                depth=unet_params["depth"]
            )

            self.t2_encoder = UNetXLEncoder(
                in_channels=1,
                starting_filters=unet_params["starting_filters"],
                depth=unet_params["depth"]
            )

        # ========================================================================
        # ATTENTION FUSION
        # ========================================================================

        if not self.use_single_modality:
            # Only use fusion for dual modality
            # Use the final encoder output channels (1024) to match original Yucca UNet
            final_channels = unet_params["starting_filters"] * 16  # 64 * 16 = 1024
            self.fusion = Task3AttentionFusion3D(
                channels=final_channels,
                use_gamma=fusion_params["use_gamma"],
                attention_type=fusion_params["attention_type"]
            )
        else:
            # Single modality - no fusion needed
            self.fusion = None

        # ========================================================================
        # REGRESSION HEAD
        # ========================================================================

        # Use the final encoder output channels (1024) to match original Yucca UNet
        final_channels = unet_params["starting_filters"] * 16  # 64 * 16 = 1024
        self.regression_head = RegressionHead(
            in_channels=final_channels,
            hidden_layers=regression_params["hidden_layers"],
            dropout_rate=regression_params["dropout_rate"]
        )

        # Age normalization parameters
        self.age_mean = config["age_mean"]
        self.age_std = config["age_std"]

        logger.info(f"Task3FusionModel initialized")
        logger.info(f"   Patch size: {self.patch_size}")
        logger.info(f"   Target spacing: {self.target_spacing}")

    def forward(self, t1: torch.Tensor = None, t2: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass through the model.

        Args:
            t1: T1 modality tensor [B, 1, D, H, W] (optional in single modality mode)
            t2: T2 modality tensor [B, 1, D, H, W] (optional in single modality mode)

        Returns:
            Predicted age (normalized) [B, 1]
        """
        if self.use_single_modality:
            # Single modality mode
            if self.single_modality == "T2" and t2 is not None:
                features, _ = self.t2_encoder(t2)  # (B, C, D', H', W')
            elif self.single_modality == "T1" and t1 is not None:
                features, _ = self.t1_encoder(t1)  # (B, C, D', H', W')
            else:
                raise ValueError(f"Single modality mode {self.single_modality} but required tensor is None")
        else:
            # Dual modality mode
            if t1 is None or t2 is None:
                raise ValueError("Dual modality mode requires both T1 and T2 tensors")

            # Encode T1 and T2
            t1_features, _ = self.t1_encoder(t1)  # (B, C, D', H', W')
            t2_features, _ = self.t2_encoder(t2)  # (B, C, D', H', W')

            # Concatenate modalities
            combined_features = torch.cat([t1_features, t2_features], dim=1)  # (B, 2*C, D', H', W')

            # Apply attention fusion
            features = self.fusion(combined_features)  # (B, C, D', H', W')

        # Regression prediction
        age_pred = self.regression_head(features)  # (B, 1)

        return age_pred

    def normalize_age(self, age: float) -> float:
        """Normalize age for training."""
        return (age - self.age_mean) / self.age_std

    def denormalize_age(self, normalized_age: float) -> float:
        """Denormalize age for inference."""
        return normalized_age * self.age_std + self.age_mean

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        modalities = [self.single_modality] if self.use_single_modality else ["T1", "T2"]
        fusion_type = "none" if self.use_single_modality else "attention"

        return {
            "model_type": "Task3FusionModel",
            "modalities": modalities,
            "single_modality_mode": self.use_single_modality,
            "fusion_type": fusion_type,
            "patch_size": self.patch_size,
            "age_normalization": {
                "mean": self.age_mean,
                "std": self.age_std
            },
            "num_parameters": sum(p.numel() for p in self.parameters()),
            "num_trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)
        }


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def create_task3_fusion_model(config: Optional[Dict[str, Any]] = None) -> Task3FusionModel:
    """
    Factory function to create Task 3 fusion model.

    Args:
        config: Optional configuration dictionary

    Returns:
        Configured Task3FusionModel instance
    """
    return Task3FusionModel(config)


def create_model_with_pretrained_weights(
    checkpoint_path: Optional[str] = None,
    device: str = "auto"
) -> Task3FusionModel:
    """
    Create model and optionally load pretrained weights.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        Model with loaded weights
    """
    model = create_task3_fusion_model()

    if checkpoint_path and os.path.exists(checkpoint_path):
        logger.info(f"Loading pretrained weights from: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=False)
        logger.info("Pretrained weights loaded successfully")

    return model


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": total_params - trainable_params
    }


def model_summary(model: nn.Module) -> str:
    """Generate model summary."""
    param_info = count_parameters(model)
    model_info = model.get_model_info() if hasattr(model, 'get_model_info') else {}

    summary = f"""
Model Summary:
==============
Total Parameters: {param_info['total']:,}
Trainable Parameters: {param_info['trainable']:,}
Non-trainable Parameters: {param_info['non_trainable']:,}
"""

    if model_info:
        summary += f"\nModel Info:\n"
        for key, value in model_info.items():
            summary += f"  {key}: {value}\n"

    return summary


if __name__ == "__main__":
    # Test model creation
    print("Testing Task 3 Model...")

    # Create model
    model = create_task3_fusion_model()
    print("Model created successfully")

    # Print model summary
    print("\n" + model_summary(model))

    # Test forward pass
    batch_size = 2
    t1 = torch.randn(batch_size, 1, 256, 256, 32)
    t2 = torch.randn(batch_size, 1, 256, 256, 32)

    with torch.no_grad():
        output = model(t1, t2)
        print(f"Forward pass successful")
        print(f"   Input shapes: T1={t1.shape}, T2={t2.shape}")
        print(f"   Output shape: {output.shape}")
        print(f"   Mean output: {output.mean().item():.3f}")
    print("Model module ready!")

#!/usr/bin/env python3
"""
Task 3 - Yucca Pipeline Single Modality T2 Training with Validation Output Recording

This script trains with Yucca pipeline (npy mode) using single modality T2,
records train/val case splits, and prepares for inference sanity check.
"""

import os
import json
import numpy as np
import torch
import lightning as L
from pathlib import Path
from typing import Dict, List, Any
import logging
import argparse

# Import our modules
from task3_config import get_task3_config
from training import train_single_fold, create_kfold_split
from preprocessing import Task3Dataset, create_data_loader
from model import create_task3_fusion_model
from discover_fomo_subjects import discover_fomo_subjects

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ValidationOutputRecorder(L.Callback):
    """Callback to record all validation outputs for comparison with inference."""

    def __init__(self, output_dir: str):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.validation_outputs = []
        self.current_epoch = 0

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """Collect validation outputs from each batch."""
        if outputs is not None:
            predictions = outputs.get('predictions', [])
            targets = outputs.get('targets', [])
            subject_ids = batch.get('subject_id', [f"batch_{batch_idx}_sample_{i}" for i in range(len(predictions))])

            self.validation_outputs.append({
                'predictions': predictions,
                'targets': targets,
                'subject_ids': subject_ids
            })

    def on_validation_epoch_end(self, trainer, pl_module):
        """Record validation outputs at the end of each validation epoch."""
        # Skip saving during sanity check (epoch -1)
        if trainer.current_epoch < 0:
            logger.info("Skipping validation output recording during sanity check")
            return

        # Save to file
        output_file = self.output_dir / f"validation_outputs_epoch_{self.current_epoch}.json"
        with open(output_file, 'w') as f:
            json.dump(self.validation_outputs, f, indent=2)

        logger.info(f"Validation outputs saved to: {output_file}")
        logger.info(f"  Epoch: {self.current_epoch}, Samples: {len(self.validation_outputs)}, MAE: {trainer.callback_metrics.get('val/mae', 0):.4f}")

        # Reset for next epoch
        self.validation_outputs.clear()
        self.current_epoch += 1

def train_yucca_t2_fold1(
    data_root: str,
    output_dir: str,
    fold_idx: int = 0,
    k_folds: int = 5
) -> Dict[str, Any]:
    """
    Train first fold with Yucca pipeline (npy mode) using single modality T2.

    Args:
        data_root: Path to data directory
        output_dir: Output directory for results
        fold_idx: Which fold to train (default: 0 for first fold)
        k_folds: Total number of folds

    Returns:
        Dictionary with training results and validation outputs
    """

    logger.info("Starting Yucca Pipeline T2 Training - Fold 1")
    logger.info("=" * 60)

    # Create output directory
    output_dir = Path(output_dir)
    fold_output_dir = output_dir / f"fold_{fold_idx + 1}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)

    # Get configuration and ensure single modality T2
    config = get_task3_config()
    config.update({
        'use_single_modality': True,
        'single_modality': 'T2',
        'use_yucca_pipeline': True,
        'yucca_input_format': 'npy',
        'k_folds': k_folds
    })

    logger.info("Configuration:")
    logger.info(f"   Single Modality: {config['single_modality']}")
    logger.info(f"   Yucca Pipeline: {config['use_yucca_pipeline']}")
    logger.info(f"   Input Format: {config['yucca_input_format']}")
    logger.info(f"   Fold: {fold_idx + 1}/{k_folds}")

    # Discover subjects and create fold splits
    logger.info("Discovering subjects...")
    subjects = discover_fomo_subjects(data_root)
    logger.info(f"   Found {len(subjects)} subjects")

    # Create k-fold splits
    logger.info(f"Creating {k_folds}-fold splits...")
    fold_splits = create_kfold_split(data_root, k_folds)

    # Get the first fold
    fold_split = fold_splits[fold_idx]

    # Save fold split information for later use
    split_info = {
        'fold_idx': fold_idx,
        'k_folds': k_folds,
        'train_subjects': fold_split['train_subjects'],
        'val_subjects': fold_split['val_subjects'],
        'data_root': str(data_root)
    }

    split_file = fold_output_dir / "fold_split_info.json"
    with open(split_file, 'w') as f:
        json.dump(split_info, f, indent=2)

    logger.info(f"   Train subjects: {len(fold_split['train_subjects'])}")
    logger.info(f"   Val subjects: {len(fold_split['val_subjects'])}")
    logger.info(f"   Split info saved to: {split_file}")

    # Create validation output recorder
    val_recorder = ValidationOutputRecorder(fold_output_dir / "validation_outputs")

    # Train the fold with validation output recording
    logger.info("Starting training...")

    fold_result = train_single_fold(
        data_root=data_root,
        fold_idx=fold_idx,
        fold_split=fold_split,
        output_dir=str(output_dir),
        config=config,
        use_pretrained=True,
        additional_callbacks=[val_recorder]
    )

    # Save final validation outputs summary
    if val_recorder.validation_outputs:
        summary_file = fold_output_dir / "validation_outputs_summary.json"
        with open(summary_file, 'w') as f:
            json.dump({
                'fold_info': split_info,
                'training_results': fold_result,
                'validation_outputs': val_recorder.validation_outputs
            }, f, indent=2)

        logger.info(f"Validation outputs summary saved to: {summary_file}")

    # Prepare results for return
    results = {
        'fold_result': fold_result,
        'fold_split_info': split_info,
        'checkpoint_path': fold_result['checkpoint_path'],
        'validation_outputs_dir': str(fold_output_dir / "validation_outputs"),
        'split_info_file': str(split_file)
    }

    logger.info("Training completed!")
    logger.info(f"   Best MAE: {fold_result['best_val_mae']:.4f}")
    logger.info(f"   Checkpoint: {fold_result['checkpoint_path']}")
    logger.info(f"   Validation outputs: {results['validation_outputs_dir']}")

    return results

def main():
    parser = argparse.ArgumentParser(description="Train Yucca T2 Fold 1 with Validation Recording")
    parser.add_argument("--data_dir", required=True, help="Data directory path")
    parser.add_argument("--output_dir", default="./runs_yucca_t2_fold1", help="Output directory")
    parser.add_argument("--fold_idx", type=int, default=0, help="Fold index (0-based)")
    parser.add_argument("--k_folds", type=int, default=5, help="Total number of folds")

    args = parser.parse_args()

    # Run training
    results = train_yucca_t2_fold1(
        data_root=args.data_dir,
        output_dir=args.output_dir,
        fold_idx=args.fold_idx,
        k_folds=args.k_folds
    )

    # Print final results
    print("\n" + "=" * 60)
    print("TRAINING RESULTS SUMMARY")
    print("=" * 60)
    print(f"Best Validation MAE: {results['fold_result']['best_val_mae']:.4f}")
    print(f"Checkpoint Path: {results['checkpoint_path']}")
    print(f"Validation Outputs: {results['validation_outputs_dir']}")
    print(f"Fold Split Info: {results['split_info_file']}")
    print("=" * 60)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Task 3 K-Fold Validation Script

This script runs k-fold cross-validation for Task 3 (Brain Age Regression)
to evaluate model performance across different data splits.

Usage:
    python run_kfold_validation.py --data_root /path/to/data --k_folds 5 --epochs 100
"""

import os
import sys
import argparse
import torch
import json
import time
from pathlib import Path
from typing import Dict, List, Any
import subprocess

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Import Task 3 components
from task3.config import get_task3_config
from task3.utils import create_task3_kfold_manager


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run Task 3 K-Fold Cross-Validation")
    
    # Data arguments
    parser.add_argument("--data_root", type=str, required=True,
                       help="Root directory containing training data")
    parser.add_argument("--input_format", type=str, default="auto",
                       choices=["auto", "npy", "nii.gz"],
                       help="Input data format (auto-detect if not specified)")
    
    # K-fold arguments
    parser.add_argument("--k_folds", type=int, default=5,
                       help="Number of folds for cross-validation")
    parser.add_argument("--stratified", action="store_true", default=True,
                       help="Use age-stratified splitting")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs per fold")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Training batch size")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers")
    
    # Model arguments
    parser.add_argument("--patch_size", type=str, default="256,256,32",
                       help="Patch size as comma-separated values (D,H,W)")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    
    # TTA arguments
    parser.add_argument("--tta_enabled", action="store_true", default=True,
                       help="Enable test-time augmentation")
    parser.add_argument("--tta_views", type=int, default=4,
                       help="Number of TTA flip views")
    parser.add_argument("--tta_offsets", type=int, default=2,
                       help="Number of TTA spatial offsets")
    
    # Hardware arguments
    parser.add_argument("--num_devices", type=int, default=1,
                       help="Number of GPUs to use")
    parser.add_argument("--precision", type=str, default="bf16-mixed",
                       choices=["32", "16", "bf16", "bf16-mixed"],
                       help="Training precision")
    
    # Output arguments
    parser.add_argument("--output_dir", type=str, default="./task3_kfold_outputs",
                       help="Output directory for k-fold results")
    parser.add_argument("--experiment_name", type=str, default="task3_kfold",
                       help="Experiment name for logging")
    
    # Other arguments
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--dry_run", action="store_true",
                       help="Run without actual training (validation only)")
    parser.add_argument("--parallel", action="store_true",
                       help="Run folds in parallel (requires multiple GPUs)")
    
    return parser.parse_args()


def create_kfold_splits(args: argparse.Namespace) -> Dict[str, Any]:
    """Create k-fold splits and validate data."""
    print("🔧 Creating k-fold splits...")
    
    # Create k-fold manager
    kfold_manager = create_task3_kfold_manager(
        k_folds=args.k_folds,
        stratified=args.stratified,
        random_seed=args.random_seed
    )
    
    # For now, we'll create dummy data to test the splitting
    # In a real scenario, you'd load actual data and extract age labels
    print("⚠️  Note: Using dummy data for split creation demonstration")
    print("   In production, load actual data and extract age labels")
    
    # Create dummy subject IDs and age labels
    n_subjects = 50  # This should match your actual data
    subject_ids = [f"subject_{i:03d}" for i in range(n_subjects)]
    age_labels = torch.normal(61.87, 15.09, (n_subjects,)).clamp(20, 100).tolist()
    
    # Create splits
    splits = kfold_manager.create_splits(subject_ids, age_labels, validate_splits=True)
    
    # Save splits for reference
    splits_file = Path(args.output_dir) / "kfold_splits.json"
    splits_file.parent.mkdir(parents=True, exist_ok=True)
    kfold_manager.save_splits(str(splits_file))
    
    print(f"✅ K-fold splits created and saved to: {splits_file}")
    return splits


def run_single_fold(args: argparse.Namespace, fold_index: int) -> Dict[str, Any]:
    """Run training for a single fold."""
    print(f"\n🚀 Running Fold {fold_index + 1}/{args.k_folds}")
    print("-" * 40)
    
    # Build training command
    cmd = [
        sys.executable, str(Path(__file__).parent / "train_task3.py"),
        "--data_root", args.data_root,
        "--fold_index", str(fold_index),
        "--k_folds", str(args.k_folds),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--patch_size", args.patch_size,
        "--learning_rate", str(args.learning_rate),
        "--tta_enabled" if args.tta_enabled else "--no-tta_enabled",
        "--tta_views", str(args.tta_views),
        "--tta_offsets", str(args.tta_offsets),
        "--num_devices", str(args.num_devices),
        "--precision", args.precision,
        "--output_dir", args.output_dir,
        "--experiment_name", args.experiment_name,
        "--random_seed", str(args.random_seed),
    ]
    
    if args.dry_run:
        cmd.append("--dry_run")
    
    print(f"📋 Command: {' '.join(cmd)}")
    
    # Run training
    start_time = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        training_time = time.time() - start_time
        
        print(f"✅ Fold {fold_index + 1} completed successfully")
        print(f"   Training time: {training_time:.1f} seconds")
        
        return {
            "fold_index": fold_index,
            "status": "success",
            "training_time": training_time,
            "stdout": result.stdout,
            "stderr": result.stderr
        }
        
    except subprocess.CalledProcessError as e:
        training_time = time.time() - start_time
        
        print(f"❌ Fold {fold_index + 1} failed")
        print(f"   Error code: {e.returncode}")
        print(f"   Training time: {training_time:.1f} seconds")
        
        return {
            "fold_index": fold_index,
            "status": "failed",
            "error_code": e.returncode,
            "training_time": training_time,
            "stdout": e.stdout,
            "stderr": e.stderr
        }


def run_kfold_validation(args: argparse.Namespace):
    """Run complete k-fold cross-validation."""
    print("🧠 Task 3 K-Fold Cross-Validation")
    print("=" * 50)
    
    # Set random seed
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
        torch.cuda.manual_seed_all(args.random_seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create k-fold splits
    splits = create_kfold_splits(args)
    
    # Store results
    results = []
    start_time = time.time()
    
    # Run each fold
    for fold_index in range(args.k_folds):
        fold_result = run_single_fold(args, fold_index)
        results.append(fold_result)
        
        # Save intermediate results
        results_file = output_dir / "kfold_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Calculate summary statistics
    total_time = time.time() - start_time
    successful_folds = sum(1 for r in results if r["status"] == "success")
    failed_folds = len(results) - successful_folds
    
    # Create summary
    summary = {
        "experiment_name": args.experiment_name,
        "data_root": args.data_root,
        "k_folds": args.k_folds,
        "stratified": args.stratified,
        "total_time": total_time,
        "successful_folds": successful_folds,
        "failed_folds": failed_folds,
        "success_rate": successful_folds / len(results),
        "results": results
    }
    
    # Save summary
    summary_file = output_dir / "kfold_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 50)
    print("📊 K-Fold Cross-Validation Summary")
    print("=" * 50)
    print(f"   Total folds: {args.k_folds}")
    print(f"   Successful: {successful_folds}")
    print(f"   Failed: {failed_folds}")
    print(f"   Success rate: {summary['success_rate']:.1%}")
    print(f"   Total time: {total_time:.1f} seconds")
    print(f"   Average time per fold: {total_time/len(results):.1f} seconds")
    
    if successful_folds > 0:
        avg_training_time = sum(r["training_time"] for r in results if r["status"] == "success") / successful_folds
        print(f"   Average training time per fold: {avg_training_time:.1f} seconds")
    
    print(f"\n📁 Results saved to: {output_dir}")
    print(f"   Summary: {summary_file}")
    print(f"   Results: {output_dir / 'kfold_results.json'}")
    print(f"   Splits: {output_dir / 'kfold_splits.json'}")
    
    if failed_folds > 0:
        print(f"\n⚠️  {failed_folds} folds failed. Check individual fold logs for details.")
        return 1
    else:
        print(f"\n✅ All folds completed successfully!")
        return 0


def main():
    """Main function."""
    try:
        args = parse_args()
        exit_code = run_kfold_validation(args)
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n⚠️  K-fold validation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ K-fold validation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

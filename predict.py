#!/usr/bin/env python3
"""
Predict CLI for Task3 Brain Age Regression

Simple command-line interface for brain age prediction.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from inference_general import predict_age


def find_best_checkpoint() -> Path:
    """Find the best available checkpoint automatically."""
    # Search for best performing model (Yucca T2 Single)
    search_paths = [
        "runs/small_kfold_test/yucca_t2_single_5epochs/folds/fold_2/checkpoints/best/best.ckpt",
        "runs/small_kfold_test/yucca_t2_single_5epochs/folds/*/checkpoints/best/best.ckpt",
        "runs/*/folds/*/checkpoints/best/best.ckpt",
        "checkpoints/best.ckpt"
    ]
    
    for pattern in search_paths:
        if '*' in pattern:
            # Use glob for wildcard patterns
            from glob import glob
            matches = glob(pattern)
            if matches:
                return Path(matches[0])
        else:
            path = Path(pattern)
            if path.exists():
                return path
    
    raise FileNotFoundError(
        "No checkpoint found. Please specify --checkpoint or ensure models are trained."
    )


def main():
    """Main prediction CLI."""
    parser = argparse.ArgumentParser(
        description="Predict brain age from MRI scans",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments (matching requested interface)
    parser.add_argument(
        '--t1',
        type=Path,
        help='Path to T1 MRI scan (.nii.gz)'
    )
    parser.add_argument(
        '--t2',
        type=Path, 
        help='Path to T2 MRI scan (.nii.gz)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Output file for prediction result'
    )
    
    # Optional arguments
    parser.add_argument(
        '--checkpoint',
        type=Path,
        help='Path to model checkpoint (auto-detected if not specified)'
    )
    parser.add_argument(
        '--pipeline',
        choices=['yucca', 'monai'],
        help='Data pipeline (auto-detected from checkpoint)'
    )
    parser.add_argument(
        '--tta',
        action='store_true',
        help='Use test-time augmentation for better accuracy'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    try:
        # Setup minimal logging
        log_level = logging.INFO if args.verbose else logging.WARNING
        logging.basicConfig(level=log_level, format='%(levelname)s: %(message)s')
        logger = logging.getLogger(__name__)
        
        # Validate inputs
        if not args.t1 and not args.t2:
            print("ERROR: At least one of --t1 or --t2 must be provided", file=sys.stderr)
            return 1
        
        if args.t1 and not args.t1.exists():
            print(f"ERROR: T1 file not found: {args.t1}", file=sys.stderr)
            return 1
        
        if args.t2 and not args.t2.exists():
            print(f"ERROR: T2 file not found: {args.t2}", file=sys.stderr)
            return 1
        
        # Find checkpoint
        if args.checkpoint:
            if not args.checkpoint.exists():
                print(f"ERROR: Checkpoint not found: {args.checkpoint}", file=sys.stderr)
                return 1
            checkpoint_path = args.checkpoint
        else:
            try:
                checkpoint_path = find_best_checkpoint()
                if args.verbose:
                    logger.info(f"Using auto-detected checkpoint: {checkpoint_path}")
            except FileNotFoundError as e:
                print(f"ERROR: {str(e)}", file=sys.stderr)
                return 1
        
        # Make prediction
        if args.verbose:
            print(f"Predicting brain age...")
            print(f"  T1: {args.t1 or 'Not provided'}")
            print(f"  T2: {args.t2 or 'Not provided'}")
            print(f"  Model: {checkpoint_path}")
        
        results = predict_age(
            t1_path=args.t1,
            t2_path=args.t2,
            checkpoint_paths=[checkpoint_path],
            pipeline=args.pipeline,
            use_tta=args.tta
        )
        
        # Save simple output
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as f:
            f.write(f"{results['predicted_age']:.1f}\n")
        
        # Print result
        print(f"Predicted age: {results['predicted_age']:.1f} years")
        if args.verbose:
            print(f"Uncertainty: ±{results['uncertainty']:.1f} years")
            print(f"Pipeline: {results['metadata']['pipeline']}")
            print(f"Modality: {results['metadata']['modality']}")
            print(f"Result saved to: {args.output}")
        
        return 0
        
    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

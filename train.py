#!/usr/bin/env python3
"""Task 3 Training Script - Simple CLI wrapper"""

import argparse
from pathlib import Path
import sys

def main():
    # Create argument parser WITHOUT importing heavy modules for --help speed
    parser = argparse.ArgumentParser(
        description="Task 3 Brain Age Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data_dir", required=True, help="Training data directory")
    parser.add_argument("--output_dir", default="./runs", help="Output directory")
    parser.add_argument("--k_folds", type=int, default=5, help="Number of folds")
    parser.add_argument("--fold_index", type=int, default=0, help="Fold index")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--max_epochs", type=int, default=100, help="Max epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--use_pretrained", action="store_true", default=True, help="Use pretrained weights")
    parser.add_argument("--no_pretrained", action="store_true", help="Disable pretrained weights")

    # Parse arguments (this will handle --help and exit quickly)
    args = parser.parse_args()

    # Only import heavy modules after argument parsing is successful
    print("Loading training modules...")
    sys.path.insert(0, str(Path(__file__).parent))

    from training import train_kfold_cv, create_kfold_split, train_single_fold
    from task3_config import get_task3_config

    # Handle output directory
    output_dir = Path(args.output_dir) / f"task3_fold{args.fold_index}"

    # Create config override
    config = get_task3_config()
    config.update({
        'batch_size': args.batch_size,
        'epochs': args.max_epochs,
        'learning_rate': args.learning_rate
    })

    # Handle pretrained weights logic
    use_pretrained = args.use_pretrained and not args.no_pretrained

    # Run training
    if args.k_folds == 1:
        folds = create_kfold_split(args.data_dir, 1)
        result = train_single_fold(args.data_dir, args.fold_index, folds[args.fold_index],
                                 str(output_dir), config, use_pretrained=use_pretrained)
    else:
        result = train_kfold_cv(args.data_dir, str(output_dir.parent), args.k_folds,
                              config=config, use_pretrained=use_pretrained)

    print(f"Training completed. Results: {result}")

if __name__ == "__main__":
    main()

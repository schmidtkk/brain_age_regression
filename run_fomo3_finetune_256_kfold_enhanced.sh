#!/bin/bash
# Task 3 - Compact 5-Fold Cross-Validation Training

set -e

echo "Task 3 - 5-Fold CV Training"
echo "============================="

# Default parameters (override with environment variables)
DATA_DIR="${DATA_DIR:-/path/to/data}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs}"
FOLDS="${FOLDS:-5}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"

echo "Configuration:"
echo "  Data: $DATA_DIR"
echo "  Output: $OUTPUT_DIR"
echo "  Folds: $FOLDS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Max Epochs: $MAX_EPOCHS"

# Run k-fold cross-validation
python train.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --k_folds "$FOLDS" \
    --batch_size "$BATCH_SIZE" \
    --max_epochs "$MAX_EPOCHS" \
    --use_pretrained

echo "Training completed!"
echo "Results: $OUTPUT_DIR"

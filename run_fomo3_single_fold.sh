#!/bin/bash
# FOMO Task 3 - Single Fold Brain Age Regression Training
# Simple script for training on a single fold or full dataset

set -e
export CUDA_VISIBLE_DEVICES=0

echo "🧠 FOMO Task 3 - Single Fold Brain Age Regression"
echo "================================================"
echo "🎯 Task: Brain age prediction training"
echo "📊 Modalities: T1w + T2w with attention fusion"
echo ""

# Configuration
SCRIPT_DIR="$(cd "$(dirname "$0")" > /dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." > /dev/null 2>&1 && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${SCRIPT_DIR}:${PYTHONPATH}"

# Default parameters (can be overridden by command line args)
DATA_DIR="${DATA_DIR:-/data/weidong/fomo-finetune/Task003_FOMO3_fusion}"
SAVE_DIR="${SAVE_DIR:-./runs}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-fomo3_single_fold_$(date +%Y%m%d_%H%M%S)}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
FOLDS="${FOLDS:-1}"
FOLD_INDEX="${FOLD_INDEX:-0}"
USE_PRETRAINED="${USE_PRETRAINED:-true}"

# Training hyperparameters
TRAIN_ARGS="--data_dir ${DATA_DIR} \
  --save_dir ${SAVE_DIR} \
  --experiment_name ${EXPERIMENT_NAME} \
  --batch_size ${BATCH_SIZE} \
  --num_workers 4 \
  --max_epochs ${MAX_EPOCHS} \
  --learning_rate ${LEARNING_RATE} \
  --weight_decay 1e-4 \
  --patience 20 \
  --k_folds ${FOLDS} \
  --fold_index ${FOLD_INDEX} \
  --age_normalization \
  --age_mean 61.87 \
  --age_std 15.09 \
  --use_tta \
  --tta_views 4"

# Add pretrained weight arguments
if [ "${USE_PRETRAINED}" = "true" ]; then
    TRAIN_ARGS="${TRAIN_ARGS} --use_pretrained"
else
    TRAIN_ARGS="${TRAIN_ARGS} --no_pretrained"
fi

echo "📋 Training Configuration:"
echo "   Data Directory: ${DATA_DIR}"
echo "   Save Directory: ${SAVE_DIR}"
echo "   Experiment: ${EXPERIMENT_NAME}"
echo "   Model: Task3FusionModel (UNet-XL + Attention Fusion)"
echo "   Batch Size: ${BATCH_SIZE}"
echo "   Max Epochs: ${MAX_EPOCHS}"
echo "   Learning Rate: ${LEARNING_RATE}"
echo "   Folds: ${FOLDS}, Fold Index: ${FOLD_INDEX}"
echo "   Age Normalization: μ=61.87, σ=15.09"
echo "   Test-Time Augmentation: Enabled (4 views)"
echo "   Pretrained Weights: ${USE_PRETRAINED}"
echo ""

# Create save directory
mkdir -p "${SAVE_DIR}"

echo "🚀 Starting training..."
echo "⏰ Started: $(date)"

START_TIME=$(date +%s)

# Execute training
if python3 train.py $TRAIN_ARGS; then
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    HOURS=$((DURATION / 3600))
    MINUTES=$(((DURATION % 3600) / 60))

    echo ""
    echo "✅ Training completed successfully!"
    echo "⏱️  Total time: ${HOURS}h ${MINUTES}m"

    # Show results location
    RESULT_DIR="${SAVE_DIR}/${EXPERIMENT_NAME}"
    if [[ -d "${RESULT_DIR}" ]]; then
        echo "📁 Results saved to: ${RESULT_DIR}"

        # Try to show best metrics if available
        METRICS_FILE="${RESULT_DIR}/metrics.csv"
        if [[ -f "${METRICS_FILE}" ]]; then
            echo ""
            echo "📊 Best Validation Metrics:"
            python3 -c "
import pandas as pd
try:
    df = pd.read_csv('${METRICS_FILE}')
    if 'val/mae' in df.columns:
        best_mae = df['val/mae'].min()
        print(f'   Best MAE: {best_mae:.4f} years')
    if 'val/corr' in df.columns:
        best_corr = df['val/corr'].max()
        print(f'   Best Correlation: {best_corr:.4f}')
except Exception as e:
    print(f'   Could not extract metrics: {e}')
"
        fi
    fi

    echo ""
    echo "🎉 Training Complete!"
    echo "==================="
    echo "📋 Next Steps:"
    echo "   1. Review training logs and metrics"
    echo "   2. Use trained model for inference"
    echo "   3. Consider fine-tuning hyperparameters"

else
    echo ""
    echo "❌ Training failed!"
    echo "   Check the logs for details"
    exit 1
fi

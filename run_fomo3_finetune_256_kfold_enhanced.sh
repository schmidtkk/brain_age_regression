#!/bin/bash
# Task 3 - K-Fold Cross-Validation Training Script
# Located in task3 folder for easy access and organization

set -e
export CUDA_VISIBLE_DEVICES=0

echo "🧠 Task 3 - K-Fold Cross-Validation Brain Age Regression"
echo "======================================================="
echo "🎯 Task: Systematic 5-fold evaluation of brain age prediction"
echo "📊 Modalities: T1w + T2w with attention fusion"
echo "📈 Metrics: Pearson Correlation, MAE (years), R²"
echo "🔬 Strategy: Age-stratified splits for balanced evaluation"
echo ""

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "$0")" > /dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." > /dev/null 2>&1 && pwd)"
TASK3_DIR="${SCRIPT_DIR}"

# Configuration
EXPERIMENT_BASE="task3_brain_age_256_kfold"
DATA_DIR="/data/weidong/fomo-finetune/Task003_FOMO3_fusion"  # Update this path as needed
OUTPUT_DIR="${PROJECT_ROOT}/runs/task3_kfold"
RESULTS_DIR="${OUTPUT_DIR}/results"
LOG_DIR="${OUTPUT_DIR}/logs"

# Create output directories
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${RESULTS_DIR}"
mkdir -p "${LOG_DIR}"

# Training hyperparameters (from task3/config/hyperparameters.py)
COMMON_ARGS="--data_root ${DATA_DIR} \
  --k_folds 5 \
  --epochs 100 \
  --batch_size 1 \
  --num_workers 4 \
  --patch_size 256,256,32 \
  --learning_rate 0.0001 \
  --num_devices 1 \
  --precision bf16-mixed"

# Validation settings for robust evaluation
VALIDATION_ARGS="--tta_enabled \
  --tta_views 4 \
  --tta_offsets 2"

echo "📋 Training Configuration:"
echo "   Experiment: ${EXPERIMENT_BASE}"
echo "   Data Directory: ${DATA_DIR}"
echo "   Task3 Directory: ${TASK3_DIR}"
echo "   Output Directory: ${OUTPUT_DIR}"
echo "   Patch Size: 256×256×32"
echo "   Loss Function: MAE (Mean Absolute Error)"
echo "   Age Normalization: Enabled"
echo "   Test-Time Augmentation: Enabled"
echo ""

# Initialize results file
RESULTS_FILE="${RESULTS_DIR}/kfold_results_summary.txt"
cat > "${RESULTS_FILE}" << EOF
Task 3 - K-Fold Cross-Validation Results
Generated: $(date)
=======================================

Experimental Setup:
- Task: Brain Age Regression (Task 3)
- Modalities: T1-weighted + T2-weighted MRI
- Architecture: UNet-XL with Multi-Modal Attention Fusion
- Cross-Validation: Age-Stratified 5-Fold
- Loss Function: Mean Absolute Error (MAE)
- Normalization: Z-score age normalization
- Test-Time Augmentation: 4 views, 2 offsets

Training Configuration:
- Patch Size: 256×256×32
- Batch Size: 1
- Learning Rate: 0.0001
- Epochs: 100
- Precision: bf16-mixed
- Devices: 1 GPU

Individual Fold Results:
========================

EOF

echo "🚀 Starting 5-fold cross-validation..."
echo ""

# Track timing and progress
START_TIME=$(date +%s)
TOTAL_FOLDS=5

# Run all 5 folds sequentially
for fold in 0 1 2 3 4; do
    FOLD_START_TIME=$(date +%s)
    fold_display=$((fold + 1))

    echo "🔄 Running Fold ${fold_display}/${TOTAL_FOLDS}..."
    echo "================================="
    echo "⏰ Started: $(date)"

    # Construct experiment name for this fold
    EXPERIMENT_NAME="${EXPERIMENT_BASE}_fold${fold}"

    # Run training for this fold
    echo "📚 Training with fold ${fold} as validation set..."

    # Execute training using task3 training script
    if cd "${PROJECT_ROOT}" && PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}:${TASK3_DIR}" python "${TASK3_DIR}/scripts/train_task3.py" \
        $COMMON_ARGS \
        $VALIDATION_ARGS \
        --fold_index ${fold} \
        --experiment_name "${EXPERIMENT_NAME}" \
        --output_dir "${OUTPUT_DIR}"; then

        FOLD_END_TIME=$(date +%s)
        FOLD_DURATION=$((FOLD_END_TIME - FOLD_START_TIME))
        FOLD_HOURS=$((FOLD_DURATION / 3600))
        FOLD_MINUTES=$(((FOLD_DURATION % 3600) / 60))

        echo "✅ Completed Fold ${fold_display}/${TOTAL_FOLDS}"
        echo "⏱️  Duration: ${FOLD_HOURS}h ${FOLD_MINUTES}m"

        # Extract and log fold results immediately
        FOLD_RESULT_DIR="${OUTPUT_DIR}/${EXPERIMENT_NAME}"
        if [[ -d "${FOLD_RESULT_DIR}" ]]; then
            echo "📊 Extracting fold results..."

            # Try to extract key metrics from metrics.csv if available
            METRICS_FILE="${FOLD_RESULT_DIR}/metrics.csv"
            if [[ -f "${METRICS_FILE}" ]]; then
                # Extract best validation metrics using Python
                BEST_METRICS=$(cd "${PROJECT_ROOT}" && PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}:${TASK3_DIR}" python -c "
import pandas as pd
import numpy as np

try:
    df = pd.read_csv('${METRICS_FILE}')

    results = {}
    # Correlation - higher is better
    if 'val/corr' in df.columns:
        val_corr = df['val/corr'].dropna()
        if len(val_corr) > 0:
            results['val_corr'] = val_corr.max()

    # MAE - lower is better
    if 'val/mae' in df.columns:
        val_mae = df['val/mae'].dropna()
        if len(val_mae) > 0:
            results['val_mae'] = val_mae.min()

    # Print results
    for metric, value in results.items():
        print(f'{metric}: {value:.4f}')

except Exception as e:
    print(f'Error extracting metrics: {e}')
")

                if [[ -n "${BEST_METRICS}" ]]; then
                    echo "   ${BEST_METRICS}"

                    # Append to results file
                    cat >> "${RESULTS_FILE}" << EOF
Fold ${fold} Results:
$(echo "${BEST_METRICS}" | sed 's/^/  /')
  Duration: ${FOLD_HOURS}h ${FOLD_MINUTES}m
  Completed: $(date)

EOF
                fi
            fi
        fi

    else
        echo "❌ Fold ${fold_display} failed!"
        echo "   Check logs for details"

        # Log failure
        cat >> "${RESULTS_FILE}" << EOF
Fold ${fold} Results:
  STATUS: FAILED
  Completed: $(date)

EOF
    fi

    echo ""
done

# Calculate total runtime
END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))
TOTAL_HOURS=$((TOTAL_DURATION / 3600))
TOTAL_MINUTES=$(((TOTAL_DURATION % 3600) / 60))

echo "📊 All folds completed! Computing aggregated metrics..."
echo "⏱️  Total Runtime: ${TOTAL_HOURS}h ${TOTAL_MINUTES}m"

# Aggregate results using our utility script
echo "🔍 Aggregating cross-validation results..."
if cd "${PROJECT_ROOT}" && PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}:${TASK3_DIR}" python "${TASK3_DIR}/utils/aggregate_kfold_results.py" \
    --results_dir "${OUTPUT_DIR}" \
    --experiment_pattern "${EXPERIMENT_BASE}_fold*" \
    --output_file "${RESULTS_FILE}" \
    --metrics "val/corr,val/mae" \
    --verbose; then

    echo "✅ Results aggregation completed!"
else
    echo "⚠️  Results aggregation failed - manual review needed"
fi

# Final summary
cat >> "${RESULTS_FILE}" << EOF

Cross-Validation Summary:
========================
Total Runtime: ${TOTAL_HOURS}h ${TOTAL_MINUTES}m
Completed: $(date)

Notes:
- Age-stratified splits ensure balanced age distribution across folds
- Test-time augmentation improves prediction robustness
- MAE loss optimized for brain age regression task
- Results suitable for publication-quality evaluation

EOF

echo ""
echo "🎉 5-Fold Cross-Validation Complete!"
echo "====================================="
echo "📈 Results summary: ${RESULTS_FILE}"
echo "📁 Individual fold checkpoints: ${OUTPUT_DIR}/"
echo "⏱️  Total time: ${TOTAL_HOURS}h ${TOTAL_MINUTES}m"
echo ""
echo "🧠 Key Metrics to Review:"
echo "   • Pearson Correlation (val/corr): Higher = Better brain age prediction"
echo "   • Mean Absolute Error (val/mae): Lower = More accurate age estimation"
echo "   • Cross-fold consistency: Lower std = More robust model"
echo ""
echo "📋 Next Steps:"
echo "   1. Review aggregated results in summary file"
echo "   2. Check individual fold performance for outliers"
echo "   3. Consider ensemble prediction using all 5 folds"
echo "   4. Analyze age bias and demographic fairness"

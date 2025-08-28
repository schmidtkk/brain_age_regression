#!/bin/bash
# FOMO Task 3 - 5-Fold Cross-Validation Brain Age Regression
# Enhanced script with age-stratified splits and comprehensive evaluation

set -e
export CUDA_VISIBLE_DEVICES=0,1

echo "🧠 FOMO Task 3 - 5-Fold Cross-Validation Brain Age Regression"
echo "=============================================================="
echo "🎯 Task: Systematic 5-fold evaluation of brain age prediction"
echo "📊 Modalities: T1w + T2w with attention fusion"
echo "📈 Metrics: Pearson Correlation, MAE (years), R²"
echo "🔬 Strategy: Age-stratified splits for balanced evaluation"
echo ""

# Configuration
SCRIPT_DIR="$(cd "$(dirname "$0")" > /dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." > /dev/null 2>&1 && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}:${SCRIPT_DIR}"

# Experiment parameters
EXPERIMENT_BASE="fomo3_brain_age_256_kfold"
DATA_DIR="/data/weidong/fomo-finetune/Task003_FOMO3_fusion"
SAVE_DIR="./runs"
RESULTS_DIR="${SAVE_DIR}/Task003_FOMO3"
RESULTS_FILE="${RESULTS_DIR}/kfold_results_summary.txt"

# Training hyperparameters (optimized for brain age regression)
COMMON_ARGS="--data_dir ${DATA_DIR} \
  --save_dir ${SAVE_DIR} \
  --experiment_base ${EXPERIMENT_BASE} \
  --model_config task3_config \
  --batch_size 2 \
  --num_workers 4 \
  --max_epochs 100 \
  --learning_rate 1e-3 \
  --weight_decay 1e-4 \
  --patience 20 \
  --k_folds 5 \
  --age_normalization \
  --age_mean 61.87 \
  --age_std 15.09 \
  --use_tta \
  --tta_views 4"

echo "📋 Training Configuration:"
echo "   Experiment: ${EXPERIMENT_BASE}"
echo "   Data Directory: ${DATA_DIR}"
echo "   Results Directory: ${RESULTS_DIR}"
echo "   Model: Task3FusionModel (UNet-XL + Attention Fusion)"
echo "   Loss Function: MAE (Mean Absolute Error)"
echo "   Age Normalization: μ=61.87, σ=15.09"
echo "   Test-Time Augmentation: Enabled (4 views)"
echo "   Cross-Validation: 5-fold"
echo ""

# Create results directory
mkdir -p "${RESULTS_DIR}"

# Initialize results file
cat > "${RESULTS_FILE}" << EOF
FOMO Task 3 - 5-Fold Cross-Validation Results
Generated: $(date)
=============================================

Experimental Setup:
- Task: Brain Age Regression (Task003_FOMO3)
- Modalities: T1-weighted + T2-weighted MRI
- Architecture: UNet-XL with Multi-Modal Attention Fusion
- Cross-Validation: Age-Stratified 5-Fold
- Loss Function: Mean Absolute Error (MAE)
- Normalization: Z-score (age_mean=61.87, age_std=15.09)
- Test-Time Augmentation: 4 views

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

    # Execute training using our Python training script
    if python train.py \
        $COMMON_ARGS \
        --fold_index ${fold} \
        --experiment_name "${EXPERIMENT_NAME}"; then

        FOLD_END_TIME=$(date +%s)
        FOLD_DURATION=$((FOLD_END_TIME - FOLD_START_TIME))
        FOLD_HOURS=$((FOLD_DURATION / 3600))
        FOLD_MINUTES=$(((FOLD_DURATION % 3600) / 60))

        echo "✅ Completed Fold ${fold_display}/${TOTAL_FOLDS}"
        echo "⏱️  Duration: ${FOLD_HOURS}h ${FOLD_MINUTES}m"

        # Extract and log fold results immediately
        FOLD_RESULT_DIR="${SAVE_DIR}/${EXPERIMENT_NAME}"
        if [[ -d "${FOLD_RESULT_DIR}" ]]; then
            echo "📊 Extracting fold results..."

            # Try to extract key metrics from training logs or metrics files
            METRICS_FILE="${FOLD_RESULT_DIR}/metrics.csv"
            if [[ -f "${METRICS_FILE}" ]]; then
                # Extract best validation metrics using Python
                BEST_METRICS=$(python3 -c "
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
            else
                echo "   No metrics file found - logging completion only"
                cat >> "${RESULTS_FILE}" << EOF
Fold ${fold} Results:
  STATUS: COMPLETED (no metrics extracted)
  Duration: ${FOLD_HOURS}h ${FOLD_MINUTES}m
  Completed: $(date)

EOF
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

# Aggregate results using Python
echo "🔍 Aggregating cross-validation results..."
python3 -c "
import os
import glob
import pandas as pd
from pathlib import Path

results_dir = Path('${SAVE_DIR}')
experiment_pattern = '${EXPERIMENT_BASE}_fold*'
output_file = '${RESULTS_FILE}'

print('Aggregating results from:', results_dir)
print('Pattern:', experiment_pattern)

# Find all fold directories
fold_dirs = list(results_dir.glob(experiment_pattern))
print(f'Found {len(fold_dirs)} fold directories')

if fold_dirs:
    all_metrics = []
    for fold_dir in fold_dirs:
        metrics_file = fold_dir / 'metrics.csv'
        if metrics_file.exists():
            try:
                df = pd.read_csv(metrics_file)
                df['fold'] = fold_dir.name
                all_metrics.append(df)
                print(f'Loaded metrics from {fold_dir.name}')
            except Exception as e:
                print(f'Error loading {metrics_file}: {e}')

    if all_metrics:
        combined_df = pd.concat(all_metrics, ignore_index=True)

        # Calculate summary statistics
        summary = []
        if 'val/corr' in combined_df.columns:
            corr_max = combined_df.groupby('fold')['val/corr'].max()
            summary.append(f'Val Correlation - Mean: {corr_max.mean():.4f}, Std: {corr_max.std():.4f}')

        if 'val/mae' in combined_df.columns:
            mae_min = combined_df.groupby('fold')['val/mae'].min()
            summary.append(f'Val MAE - Mean: {mae_min.mean():.4f}, Std: {mae_min.std():.4f}')

        # Write summary to file
        with open(output_file, 'a') as f:
            f.write('\\nAggregated Results:\\n')
            f.write('===================\\n')
            for line in summary:
                f.write(line + '\\n')
                print(line)

        print('✅ Results aggregation completed!')
    else:
        print('⚠️  No metrics files found to aggregate')
else:
    print('⚠️  No fold directories found')
"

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
echo "📁 Individual fold checkpoints: ${SAVE_DIR}/"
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

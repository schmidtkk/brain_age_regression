#!/bin/bash
# Inference Scripts for Task3
# Usage: bash inference_scripts.sh [OPTION]

set -e  # Exit on any error

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate conda environment
echo "Activating conda environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate fomo

# Data directories
YUCCA_DATA="/data/weidong/fomo-finetune/Task003_FOMO3_fusion"
MONAI_DATA="/data/weidong/fomo_finetune/fomo-task3"

# Function to run single model inference
single_inference() {
    local checkpoint_path=$1
    local data_dir=$2
    local output_path=$3
    local gpu_id=${4:-0}
    local use_tta=${5:-false}
    
    echo "=============================================="
    echo "Single Model Inference"
    echo "Checkpoint: $checkpoint_path"
    echo "Data: $data_dir"
    echo "Output: $output_path"
    echo "TTA: $use_tta"
    echo "=============================================="
    
    # Set GPU environment
    export CUDA_VISIBLE_DEVICES=$gpu_id
    
    # Build inference command
    CMD="python inference.py \
        --data_dir \"$data_dir\" \
        --checkpoint_path \"$checkpoint_path\" \
        --output_path \"$output_path\" \
        --batch_size 2 \
        --gpu_id $gpu_id \
        --device cuda \
        --output_format csv \
        --verbose"
    
    # Add TTA if requested
    if [ "$use_tta" == "true" ]; then
        CMD="$CMD --use_tta --tta_flips 0 1 --tta_rotations 0 5 -5 --tta_scales 1.0 0.95 1.05"
    fi
    
    echo "Command: $CMD"
    echo ""
    
    # Execute inference
    eval $CMD
    
    echo "Single inference completed: $output_path"
}

# Function to run k-fold ensemble inference
kfold_inference() {
    local checkpoint_pattern=$1
    local data_dir=$2
    local output_path=$3
    local gpu_id=${4:-0}
    local use_tta=${5:-false}
    
    echo "=============================================="
    echo "K-Fold Ensemble Inference"
    echo "Pattern: $checkpoint_pattern"
    echo "Data: $data_dir"
    echo "Output: $output_path"
    echo "TTA: $use_tta"
    echo "=============================================="
    
    # Set GPU environment
    export CUDA_VISIBLE_DEVICES=$gpu_id
    
    # Build inference command
    CMD="python inference.py \
        --data_dir \"$data_dir\" \
        --kfold_checkpoint_pattern \"$checkpoint_pattern\" \
        --output_path \"$output_path\" \
        --batch_size 2 \
        --gpu_id $gpu_id \
        --device cuda \
        --output_format csv \
        --kfold_ensemble_mode mean \
        --verbose"
    
    # Add TTA if requested
    if [ "$use_tta" == "true" ]; then
        CMD="$CMD --use_tta --tta_flips 0 1 --tta_rotations 0 5 -5 --tta_scales 1.0 0.95 1.05"
    fi
    
    echo "Command: $CMD"
    echo ""
    
    # Execute inference
    eval $CMD
    
    echo "K-fold inference completed: $output_path"
}

# Function to test inference with example checkpoint
test_inference() {
    echo "Testing inference with example checkpoints..."
    
    # Look for any available checkpoint
    CHECKPOINT=$(find ./runs -name "best.ckpt" -type f | head -1)
    
    if [ -z "$CHECKPOINT" ]; then
        echo "No trained checkpoints found. Please run training first."
        echo "Example: bash train_scripts.sh test"
        exit 1
    fi
    
    echo "Found checkpoint: $CHECKPOINT"
    
    # Test single model inference (no TTA)
    single_inference "$CHECKPOINT" "$YUCCA_DATA" "./test_single_no_tta.csv" 0 false
    
    # Test single model inference with TTA
    single_inference "$CHECKPOINT" "$YUCCA_DATA" "./test_single_tta.csv" 0 true
    
    # Look for k-fold pattern
    FOLD_DIR=$(dirname $(dirname "$CHECKPOINT"))
    KFOLD_PATTERN="$FOLD_DIR/fold_*/fold_*/checkpoints/best/best.ckpt"
    
    # Check if k-fold pattern exists
    if ls $KFOLD_PATTERN 1> /dev/null 2>&1; then
        echo "Found k-fold pattern: $KFOLD_PATTERN"
        
        # Test k-fold ensemble (no TTA)
        kfold_inference "$KFOLD_PATTERN" "$YUCCA_DATA" "./test_kfold_no_tta.csv" 0 false
        
        # Test k-fold ensemble with TTA
        kfold_inference "$KFOLD_PATTERN" "$YUCCA_DATA" "./test_kfold_tta.csv" 0 true
    else
        echo "K-fold pattern not found, skipping ensemble tests"
    fi
    
    echo "Test inference completed!"
}

# Function to run comprehensive inference comparison
full_inference() {
    local exp_dir=$1
    local data_dir=$2
    
    if [ -z "$exp_dir" ] || [ ! -d "$exp_dir" ]; then
        echo "Usage: bash inference_scripts.sh full <experiment_directory> [data_directory]"
        echo "Example: bash inference_scripts.sh full ./runs/yucca_T2_5ep_test_20250830_120000"
        exit 1
    fi
    
    if [ -z "$data_dir" ]; then
        data_dir="$YUCCA_DATA"  # Default to Yucca data
    fi
    
    echo "Running comprehensive inference on: $exp_dir"
    echo "Data directory: $data_dir"
    
    # Create output directory
    OUTPUT_DIR="$exp_dir/inference_results"
    mkdir -p "$OUTPUT_DIR"
    
    # Find single checkpoint (fold 1)
    SINGLE_CHECKPOINT=$(find "$exp_dir" -path "*/fold_1/*" -name "best.ckpt" | head -1)
    
    if [ -n "$SINGLE_CHECKPOINT" ]; then
        echo "Found single checkpoint: $SINGLE_CHECKPOINT"
        
        # Single model (no TTA)
        single_inference "$SINGLE_CHECKPOINT" "$data_dir" "$OUTPUT_DIR/single_no_tta.csv" 0 false
        
        # Single model with TTA
        single_inference "$SINGLE_CHECKPOINT" "$data_dir" "$OUTPUT_DIR/single_tta.csv" 0 true
    fi
    
    # K-fold ensemble pattern
    KFOLD_PATTERN="$exp_dir/folds/fold_*/fold_*/checkpoints/best/best.ckpt"
    
    if ls $KFOLD_PATTERN 1> /dev/null 2>&1; then
        echo "Found k-fold pattern: $KFOLD_PATTERN"
        
        # K-fold ensemble (no TTA)
        kfold_inference "$KFOLD_PATTERN" "$data_dir" "$OUTPUT_DIR/kfold_no_tta.csv" 0 false
        
        # K-fold ensemble with TTA
        kfold_inference "$KFOLD_PATTERN" "$data_dir" "$OUTPUT_DIR/kfold_tta.csv" 0 true
    fi
    
    echo "Full inference completed! Results in: $OUTPUT_DIR"
}

# Main execution
case "${1:-help}" in
    "test")
        test_inference
        ;;
    "single")
        if [ $# -lt 4 ]; then
            echo "Usage: bash inference_scripts.sh single <checkpoint> <data_dir> <output> [gpu_id] [use_tta]"
            echo "Example: bash inference_scripts.sh single ./runs/exp/fold_1/best.ckpt /data/test ./result.csv 0 true"
            exit 1
        fi
        single_inference "$2" "$3" "$4" "${5:-0}" "${6:-false}"
        ;;
    "kfold")
        if [ $# -lt 4 ]; then
            echo "Usage: bash inference_scripts.sh kfold <pattern> <data_dir> <output> [gpu_id] [use_tta]"
            echo "Example: bash inference_scripts.sh kfold './runs/exp/fold_*/best.ckpt' /data/test ./result.csv 0 true"
            exit 1
        fi
        kfold_inference "$2" "$3" "$4" "${5:-0}" "${6:-false}"
        ;;
    "full")
        full_inference "$2" "$3"
        ;;
    "help"|"-h"|"--help")
        echo "Usage: bash inference_scripts.sh [OPTION]"
        echo ""
        echo "Options:"
        echo "  test                              Test inference with available checkpoints"
        echo "  single <ckpt> <data> <out> [gpu] [tta]  Single model inference"
        echo "  kfold <pattern> <data> <out> [gpu] [tta]  K-fold ensemble inference"
        echo "  full <exp_dir> [data_dir]         Comprehensive inference on experiment"
        echo "  help                              Show this help message"
        echo ""
        echo "Parameters:"
        echo "  ckpt       Path to checkpoint file"
        echo "  pattern    Glob pattern for k-fold checkpoints"
        echo "  data       Data directory path"
        echo "  out        Output CSV file path"
        echo "  gpu        GPU ID (default: 0)"
        echo "  tta        Use TTA: true/false (default: false)"
        echo "  exp_dir    Experiment directory containing folds"
        echo "  data_dir   Data directory (default: Yucca data)"
        echo ""
        echo "Examples:"
        echo "  bash inference_scripts.sh test"
        echo "  bash inference_scripts.sh single ./runs/exp/best.ckpt /data/test ./pred.csv 0 true"
        echo "  bash inference_scripts.sh kfold './runs/exp/fold_*/best.ckpt' /data/test ./pred.csv"
        echo "  bash inference_scripts.sh full ./runs/yucca_T2_100ep_prod_20250830"
        ;;
    *)
        echo "Unknown option: $1"
        echo "Use 'bash inference_scripts.sh help' for usage information"
        exit 1
        ;;
esac

#!/bin/bash
# Production K-Fold Training Scripts for Task3
# Usage: bash train_scripts.sh [test|yucca_t2|yucca_dual|monai_t2|monai_dual]

set -e  # Exit on any error

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate conda environment
echo "Activating conda environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate fomo

# Verify GPU availability
echo "GPU Status:"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits

# Data directories
YUCCA_DATA="/data/weidong/fomo-finetune/Task003_FOMO3_fusion"
MONAI_DATA="/data/weidong/fomo_finetune/fomo-task3"

# Function to run training with specified configuration
run_training() {
    local pipeline=$1
    local modality=$2
    local epochs=$3
    local gpu_id=$4
    local output_suffix=$5
    
    # Set data directory based on pipeline
    if [ "$pipeline" == "yucca" ]; then
        DATA_DIR="$YUCCA_DATA"
    else
        DATA_DIR="$MONAI_DATA"
    fi
    
    # Create output directory with timestamp
    # Note: train_kfold.py will detect this pre-structured directory
    # and use it directly (no nested experiment directory)
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    OUTPUT_DIR="./runs/${pipeline}_${modality}_${epochs}ep_${output_suffix}_${TIMESTAMP}"
    
    echo "=============================================="
    echo "Training: $pipeline pipeline, $modality modality"
    echo "Epochs: $epochs, GPU: $gpu_id"
    echo "Output: $OUTPUT_DIR"
    echo "=============================================="
    
    # GPU environment will be set by train_kfold.py via --gpu_id parameter
    
    # Build training command
    CMD="python train_kfold.py \
        --data_dir \"$DATA_DIR\" \
        --output_dir \"$OUTPUT_DIR\" \
        --k_folds 5 \
        --epochs $epochs \
        --batch_size 2 \
        --learning_rate 1e-4 \
        --num_workers 8 \
        --accelerator gpu \
        --devices 1 \
        --gpu_id $gpu_id \
        --data_pipeline $pipeline"
    
    # Add modality flag if not dual
    if [ "$modality" != "dual" ]; then
        CMD="$CMD --single_modality $modality"
    fi
    
    # Add early stopping flag only for test runs
    if [ "$output_suffix" == "test" ]; then
        CMD="$CMD --early_stopping --patience 3"
    fi
    
    echo "Command: $CMD"
    echo ""
    
    # Execute training
    eval $CMD
    
    echo "Training completed: $OUTPUT_DIR"
}

# Function to run test training (few epochs)
test_training() {
    echo "Running test training (3 epochs) on all configurations..."
    
    # Test Yucca T2 (fastest)
    run_training "yucca" "T2" 3 0 "test"
    
    # Test Yucca Dual
    run_training "yucca" "dual" 3 0 "test"
    
    # Test MONAI T2
    run_training "monai" "T2" 3 0 "test"
    
    # Test MONAI Dual
    run_training "monai" "dual" 3 0 "test"
    
    echo "All test training completed!"
}

# Function to run production training (100 epochs)
production_training() {
    local config=$1
    
    case $config in
        "yucca_t2")
            run_training "yucca" "T2" 100 0 "prod"
            ;;
        "yucca_dual")
            run_training "yucca" "dual" 100 0 "prod"
            ;;
        "monai_t2")
            run_training "monai" "T2" 5 1 "prod"
            ;;
        "monai_dual")
            run_training "monai" "dual" 100 0 "prod"
            ;;
        *)
            echo "Unknown configuration: $config"
            echo "Available: yucca_t2, yucca_dual, monai_t2, monai_dual"
            exit 1
            ;;
    esac
}

# Main execution
case "${1:-test}" in
    "test")
        test_training
        ;;
    "yucca_t2"|"yucca_dual"|"monai_t2"|"monai_dual")
        production_training "$1"
        ;;
    "help"|"-h"|"--help")
        echo "Usage: bash train_scripts.sh [OPTION]"
        echo ""
        echo "Options:"
        echo "  test        Run test training (3 epochs) on all configurations"
        echo "  yucca_t2    Run production training (100 epochs) with Yucca pipeline, T2 modality"
        echo "  yucca_dual  Run production training (100 epochs) with Yucca pipeline, dual modality"
        echo "  monai_t2    Run production training (100 epochs) with MONAI pipeline, T2 modality"
        echo "  monai_dual  Run production training (100 epochs) with MONAI pipeline, dual modality"
        echo "  help        Show this help message"
        echo ""
        echo "Examples:"
        echo "  bash train_scripts.sh test           # Test all configurations"
        echo "  bash train_scripts.sh yucca_t2       # Production Yucca T2 training"
        echo "  bash train_scripts.sh monai_dual     # Production MONAI dual training"
        ;;
    *)
        echo "Unknown option: $1"
        echo "Use 'bash train_scripts.sh help' for usage information"
        exit 1
        ;;
esac

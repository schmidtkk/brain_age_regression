# Task 3 - Brain Age Regression Training Guide

## Overview
This guide explains how to run Task 3 (Brain Age Regression) training using the components in this folder.

## Current Status (August 28, 2025)

### ✅ Completed Components
- **Training Pipeline**: Complete k-fold cross-validation training system
- **Model Architecture**: T1/T2 fusion model with attention mechanism
- **Data Loading**: Support for .npy format with automatic resizing
- **Configuration**: Hard-coded parameters for reproducible results
- **Dependencies**: All required packages installed and tested

### ⚠️ Known Issues & Missing Components
- **Patch Size Mismatch**: Data dimensions are ~278×210×24, configured for 256×256×32
- **Inference Missing**: No inference code for NIfTI (.nii.gz) input
- **Data Format**: Training uses .npy, inference needs .nii.gz support
- **Output Location**: Inference should be in `/data/weidong/fomo_finetune/fomo-task3`

### 📋 Implementation Plan Status
**Ready for Review** - Comprehensive plan created for:
1. **Phase 1**: Configuration & Data Alignment (256×256×32 patch size)
2. **Phase 2**: Inference System Development (NIfTI support)
3. **Phase 3**: Integration & Testing
4. **Phase 4**: Documentation & Deployment

**Next Action**: Awaiting user approval to begin implementation.

See `TASK3_IMPLEMENTATION_PLAN.md` for detailed specifications.

## Quick Start

### 1. Run K-Fold Cross-Validation (Recommended)
```bash
# From the task3 folder
./run_fomo3_finetune_256_kfold_enhanced.sh
```

This will run 5-fold cross-validation with age-stratified splits and generate comprehensive results.

### 2. Run Single Fold Training
```bash
# From the project root
PYTHONPATH=src python task3/scripts/train_task3.py \
    --data_root /path/to/data \
    --fold_index 0 \
    --k_folds 5 \
    --epochs 100 \
    --batch_size 2
```

### 3. Run K-Fold Validation (Alternative)
```bash
# From the project root
PYTHONPATH=src python task3/scripts/run_kfold_validation.py \
    --data_root /path/to/data \
    --k_folds 5 \
    --epochs 100
```

## Configuration

### Hyperparameters
All training hyperparameters are defined in `config/hyperparameters.py`:
- Model architecture (UNet-XL with attention fusion)
- Training settings (learning rate, batch size, epochs)
- Data processing (patch size, augmentation)
- Validation (k-fold, TTA settings)
- Loss and metrics (MAE, correlation, R²)

### Model Configuration
Model settings are in `config/task3_config.py`:
- Pretrained weight loading toggle
- Checkpoint paths
- Age normalization settings
- Hardware configuration

## Data Preparation

### Expected Data Structure
```
/path/to/data/
├── train/
│   ├── subject_001/
│   │   ├── t1.nii.gz
│   │   ├── t2.nii.gz
│   │   └── age.txt
│   ├── subject_002/
│   │   ├── t1.nii.gz
│   │   ├── t2.nii.gz
│   │   └── age.txt
│   └── ...
└── val/
    └── ... (same structure)
```

### Data Format
- **Images**: T1 and T2 weighted MRI scans (.nii.gz or .npy)
- **Labels**: Age values in text files (one value per line)
- **Preprocessing**: Automatic preprocessing with yucca framework

## Output Structure

### Results Location
```
runs/task3_kfold/
├── results/
│   └── kfold_results_summary.txt  # Aggregated results
├── logs/                          # Training logs
└── task3_brain_age_256_kfold_fold0/  # Individual fold results
    ├── metrics.csv               # Training metrics
    ├── checkpoints/              # Model checkpoints
    └── config.yaml               # Training configuration
```

### Key Metrics
- **val/corr**: Pearson correlation (higher = better)
- **val/mae**: Mean absolute error in years (lower = better)
- **val/r2**: R-squared coefficient (higher = better)

## Customization

### Modify Hyperparameters
Edit `config/hyperparameters.py` to change:
- Learning rate, batch size, epochs
- Model architecture parameters
- Data augmentation settings
- Validation configuration

### Enable/Disable Pretrained Weights
Edit `config/task3_config.py`:
```python
config = {
    "use_pretrained_weights": True,  # Set to False to disable
    "pretrained_ckpt_paths": {
        "t1": "/path/to/t1.ckpt",
        "t2": "/path/to/t2.ckpt"
    }
}
```

### Change Data Paths
Update the `DATA_DIR` variable in the shell script:
```bash
DATA_DIR="/your/custom/data/path"  # Change this line
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in hyperparameters.py
   - Decrease patch size
   - Use fewer GPUs (--num_devices 1)

2. **Data Loading Errors**
   - Check data directory structure
   - Verify T1/T2 file naming
   - Ensure age.txt files contain valid numbers

3. **Pretrained Weight Loading Fails**
   - Verify checkpoint file paths
   - Check if checkpoint files exist
   - Set `use_pretrained_weights: False` to disable

4. **Validation Metrics are NaN**
   - Check age normalization settings
   - Verify data preprocessing
   - Ensure proper data format

### Getting Help

1. **Check Logs**: Look at `runs/task3_kfold/logs/` for detailed error messages
2. **Run Tests**: Execute `python task3/tests/test_models.py` to verify setup
3. **Validate Config**: Run `python task3/config/hyperparameters.py` to check hyperparameters

## Advanced Usage

### Custom Training Script
Create your own training script using the Task 3 components:

```python
from task3.config import get_task3_config, get_task3_hyperparams
from task3.models import create_task3_fusion_model
from task3.data import create_task3_datamodule
from task3.training import create_task3_trainer

# Load configuration
config = get_task3_config()
hyperparams = get_task3_hyperparams()

# Create model and data module
model = create_task3_fusion_model(config)
datamodule = create_task3_datamodule(config, hyperparams)

# Create trainer and train
trainer = create_task3_trainer(hyperparams)
trainer.fit(model, datamodule)
```

### Ensemble Prediction
After training multiple folds, create an ensemble:

```python
# Load all fold models
models = []
for fold in range(5):
    model = create_task3_fusion_model(use_pretrained=False)
    checkpoint_path = f"runs/task3_kfold/task3_brain_age_256_kfold_fold{fold}/checkpoints/best.ckpt"
    model.load_state_dict(torch.load(checkpoint_path)['state_dict'])
    models.append(model)

# Ensemble prediction
def ensemble_predict(t1_input, t2_input):
    predictions = []
    for model in models:
        with torch.no_grad():
            pred = model(t1_input, t2_input)
            predictions.append(pred)
    return torch.stack(predictions).mean(dim=0)
```

## Performance Tips

1. **Multi-GPU Training**: Set `num_devices: 2` in hyperparameters for faster training
2. **Mixed Precision**: Use `bf16-mixed` precision to save memory and speed up training
3. **Data Loading**: Increase `num_workers` if you have many CPU cores
4. **Memory Optimization**: Reduce patch size or batch size if getting OOM errors

## Next Steps

1. **Review Results**: Check the aggregated results in `kfold_results_summary.txt`
2. **Model Selection**: Choose the best performing fold or create an ensemble
3. **Inference**: Use the trained model for brain age prediction on new data
4. **Publication**: Results are formatted for scientific publication

---
**Happy Training!** 🧠✨

# Task 3 Refactoring Implementation Plan

**Status**: Implementation Started  
**Document**: `IMPLEMENTATION_PLAN.md`  
**Location**: `task3/` folder  

---

## 🎯 **Refactoring Goals**

### **Primary Objectives**
1. **Eliminate K-Fold Issues**: Replace problematic k-fold implementation with proper cross-validation
2. **Fix TTA Mismatch**: Align test-time augmentation with training augmentations
3. **Simplify Model Architecture**: Remove dynamic loading, implement hard-coded fusion model
4. **Enhance Preprocessing**: Support both `.npy` and `.nii.gz` inputs with validation

### **Architecture Changes**
- **Before**: Complex dynamic model loading with fusion_mode/fusion_type parameters
- **After**: Hard-coded T1/T2 dual-modality pipeline with static fusion model

---

## 📋 **Stage 1: Analysis & Planning** ✅ **COMPLETE**
**Goal**: Complete understanding of current Task 3 implementation  
**Success Criteria**: Documented current architecture, identified all dependencies  
**Tests**: Code review and dependency mapping  
**Status**: ✅ Complete  

### **Current Implementation Analysis**
- **Main Script**: `run_fomo3_finetune_256_kfold_enhanced.sh` (262 lines)
- **Core Logic**: `src/finetune.py` with task3_config integration
- **Data Pipeline**: `src/data/preprocess/fomo3_fusion.py`
- **Model Architecture**: `src/models/fusion/attention_fusion.py`
- **Configuration**: `src/data/task_configs.py` (task3_config)

### **Key Dependencies Identified**
1. **Yucca Framework**: Data loading, preprocessing, augmentation
2. **Lightning**: Training orchestration and callbacks
3. **Custom Fusion**: Attention-based multi-modal fusion
4. **Data Formats**: `.npy` (training) vs `.nii.gz` (inference)

### **Deliverables Created**
- ✅ `IMPLEMENTATION_PLAN.md` - This comprehensive plan
- ✅ `CURRENT_ANALYSIS.md` - Current implementation analysis
- ✅ `README.md` - Project overview
- ✅ `SUMMARY.md` - Executive summary
- ✅ Complete folder structure with `__init__.py` files

---

## 🏗️ **Stage 2: Core Architecture Refactoring** 🔄 **IN PROGRESS**
**Goal**: Create simplified, hard-coded Task 3 pipeline  
**Success Criteria**: Static fusion model with T1/T2 inputs, no dynamic loading  
**Tests**: Model initialization, forward pass validation  
**Status**: 🔄 In Progress  

### **New Components to Create**
1. **`task3_fusion_model.py`**: Hard-coded dual-modality fusion model
2. **`task3_config.py`**: Simplified, static configuration
3. **`task3_datamodule.py`**: Dedicated data loading for Task 3
4. **`task3_trainer.py`**: Simplified training pipeline

### **Architecture Simplification**
```python
# Before (Dynamic)
--fusion_mode fusion \
--fusion_type attention \
--modality_mapping "T1=t1,T2=t2"

# After (Static)
class Task3FusionModel(nn.Module):
    def __init__(self):
        # Hard-coded T1/T2 fusion architecture
        # No dynamic parameters
```

### **Implementation Steps**
1. **Create Base Configuration** ✅ **COMPLETE**
2. **Implement Fusion Model** ✅ **COMPLETE**
3. **Create Data Module** 🔄 **IN PROGRESS**
4. **Implement Trainer** ⏳ (Pending)

---

## 🔄 **Stage 3: Data Pipeline Enhancement** ⏳ **PENDING**
**Goal**: Support both `.npy` and `.nii.gz` inputs with cross-validation  
**Success Criteria**: Consistent preprocessing results between formats  
**Tests**: Format conversion validation, preprocessing consistency  
**Status**: ⏳ Pending  

### **Data Sources**
- **`.nii.gz`**: `/data/weidong/fomo_finetune/fomo-task3/`
- **`.npy`**: `/data/weidong/fomo-finetune/Task003_FOMO3_fusion/`

### **Preprocessing Pipeline**
1. **Input Handler**: Detect and load both file formats
2. **Format Converter**: `.nii.gz` → `.npy` for training compatibility
3. **Validation**: Cross-verify preprocessing results
4. **Unified Interface**: Single preprocessing function for both formats

---

## 🧪 **Stage 4: K-Fold & TTA Fixes** ⏳ **PENDING**
**Goal**: Implement proper k-fold cross-validation and aligned TTA  
**Success Criteria**: Correct dataset splitting, consistent augmentation  
**Tests**: K-fold validation, TTA consistency verification  
**Status**: ⏳ Pending  

### **K-Fold Implementation**
- **Current Issue**: Incorrect dataset splitting logic
- **Solution**: Implement proper stratified k-fold for regression
- **Age Stratification**: Ensure balanced age distribution across folds

### **TTA Alignment**
- **Current Issue**: TTA exceeds training augmentation scope
- **Solution**: Limit TTA to Yucca basic augmentation set
- **Consistency**: Same transforms for training and inference

---

## 🚀 **Stage 5: Training Pipeline Integration** ⏳ **PENDING**
**Goal**: Integrate all components into working training pipeline  
**Success Criteria**: End-to-end training with new architecture  
**Tests**: Full training cycle, validation metrics  
**Status**: ⏳ Pending  

### **Training Script**
- **Simplified Arguments**: Remove complex fusion parameters
- **Hard-coded Model**: Direct T1/T2 pipeline loading
- **Fixed Hyperparameters**: All parameters in initialization script

### **Validation & Metrics**
- **Brain Age Regression**: MAE, Pearson correlation, R²
- **Cross-validation**: Proper k-fold results aggregation
- **Consistency**: Reproducible results across runs

---

## 📁 **New File Structure**

```
task3/
├── IMPLEMENTATION_PLAN.md          # This document
├── README.md                       # Task 3 documentation
├── CURRENT_ANALYSIS.md             # Current implementation analysis
├── SUMMARY.md                      # Executive summary
├── config/
│   ├── __init__.py
│   ├── task3_config.py            # Simplified configuration
│   └── hyperparameters.py         # Fixed hyperparameters
├── models/
│   ├── __init__.py
│   ├── task3_fusion_model.py     # Hard-coded fusion model
│   └── task3_regression_head.py   # Age regression head
├── data/
│   ├── __init__.py
│   ├── task3_datamodule.py       # Task 3 data loading
│   ├── task3_dataset.py          # Task 3 dataset
│   └── preprocessing/
│       ├── __init__.py
│       ├── nii_to_npy.py         # Format conversion
│       └── validation.py         # Preprocessing validation
├── training/
│   ├── __init__.py
│   ├── task3_trainer.py          # Simplified trainer
│   └── callbacks.py               # Task 3 specific callbacks
├── inference/
│   ├── __init__.py
│   ├── task3_predictor.py        # Inference pipeline
│   └── model_loader.py            # Static model loading
├── utils/
│   ├── __init__.py
│   ├── kfold_utils.py            # Proper k-fold implementation
│   └── tta_utils.py               # Aligned TTA utilities
└── scripts/
    ├── train_task3.py             # Main training script
    ├── run_kfold_validation.py    # K-fold validation script
    └── validate_preprocessing.py  # Preprocessing validation
```

---

## 🔧 **Technical Implementation Details**

### **Fusion Model Architecture**
```python
class Task3FusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # T1 encoder (fixed architecture)
        self.t1_encoder = UNetXL(...)
        
        # T2 encoder (fixed architecture)  
        self.t2_encoder = UNetXL(...)
        
        # Attention fusion (hard-coded)
        self.fusion = AttentionFusion3D(...)
        
        # Regression head (age prediction)
        self.regression_head = nn.Sequential(...)
    
    def forward(self, t1_input, t2_input):
        # Fixed forward pass, no dynamic routing
```

### **Configuration Simplification**
```python
# task3_config.py
TASK3_CONFIG = {
    "task_name": "Task003_FOMO3",
    "modalities": ("T1", "T2"),
    "task_type": "regression",
    "fusion_type": "attention",  # Fixed, not dynamic
    "model_architecture": "unet_xl",  # Fixed
    "patch_size": [256, 256, 32],  # Fixed
    # All other parameters hard-coded
}
```

---

## 📊 **Success Metrics**

### **Functionality**
- [ ] Hard-coded fusion model loads successfully
- [ ] T1/T2 dual-modality pipeline works end-to-end
- [ ] Both `.npy` and `.nii.gz` inputs supported
- [ ] Preprocessing validation passes

### **Performance**
- [ ] K-fold cross-validation produces correct splits
- [ ] TTA consistent with training augmentations
- [ ] Training metrics match or exceed current performance
- [ ] No dynamic loading overhead

### **Code Quality**
- [ ] No complex fusion parameters
- [ ] Clear, documented architecture
- [ ] Comprehensive test coverage
- [ ] Follows project conventions

---

## ⏱️ **Timeline Estimate**

- **Stage 1**: ✅ 1-2 days (Analysis & Planning) - **COMPLETE**
- **Stage 2**: 🔄 3-4 days (Core Architecture) - **IN PROGRESS**
- **Stage 3**: ⏳ 2-3 days (Data Pipeline) - **PENDING**
- **Stage 4**: ⏳ 2-3 days (K-Fold & TTA) - **PENDING**
- **Stage 5**: ⏳ 2-3 days (Integration & Testing) - **PENDING**

**Total**: 10-15 days for complete refactoring

---

## ❓ **Review Questions**

1. **Architecture**: Is the hard-coded fusion model approach acceptable?
2. **Data Formats**: Should we prioritize `.nii.gz` or `.npy` as primary format?
3. **K-Fold**: What is the preferred k-fold implementation (5-fold, 10-fold)?
4. **TTA**: What specific Yucca augmentations should be allowed for TTA?
5. **Timeline**: Is the 10-15 day timeline acceptable?

---

## 📝 **Implementation Log**

### **2024-12-19 - Stage 1 Complete**
- ✅ Analyzed current Task 3 implementation
- ✅ Identified all critical issues
- ✅ Created comprehensive documentation
- ✅ Established folder structure
- ✅ Ready to begin Stage 2

### **2024-12-19 - Stage 2 Started**
- ✅ Created base configuration files
- ✅ Implemented fusion model architecture
- 🔄 Next: Creating data module for Task 3

---

## ⚠️ **IMPORTANT: Conda Environment Requirement**

**CRITICAL**: Before running any shell commands or tests, **ALWAYS** activate the conda environment first:

```bash
conda activate fomo
```

**Why this is required:**
- The Task 3 implementation uses PyTorch and other dependencies
- These are only available in the `fomo` conda environment
- Without activation, tests will fail with "ModuleNotFoundError"
- All shell commands, tests, and model validations require this environment

**When to activate:**
- ✅ Before running `python3` commands
- ✅ Before testing configuration files
- ✅ Before testing model files
- ✅ Before running any training scripts
- ✅ Before any shell-based validation

**Example workflow:**
```bash
# 1. Always activate first
conda activate fomo

# 2. Then run tests/commands
python3 task3/config/task3_config.py
python3 task3/models/task3_fusion_model.py
```

**Remember**: This is a **MANDATORY** step for all Task 3 development and testing activities.

---

**Next Action**: Continue with Stage 2 implementation

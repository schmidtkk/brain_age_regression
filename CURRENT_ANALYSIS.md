# Task 3 Current Implementation Analysis

**Status**: Analysis Complete  
**Document**: `CURRENT_ANALYSIS.md`  
**Purpose**: Document current implementation for refactoring reference  

---

## 🔍 **Current Architecture Overview**

### **Main Components**
1. **Training Script**: `run_fomo3_finetune_256_kfold_enhanced.sh` (262 lines)
2. **Core Logic**: `src/finetune.py` with task3_config integration
3. **Data Pipeline**: `src/data/preprocess/fomo3_fusion.py`
4. **Model Architecture**: `src/models/fusion/attention_fusion.py`
5. **Configuration**: `src/data/task_configs.py` (task3_config)

---

## 📊 **Current Task 3 Configuration**

### **From `src/data/task_configs.py`**
```python
task3_config = {
    "task_name": "Task003_FOMO3",
    "crop_to_nonzero": True,
    "deep_supervision": False,
    "modalities": ("T1", "T2"),
    "norm_op": "volume_wise_znorm",
    "num_classes": 1,  # For regression, output dimension is 1
    "keep_aspect_ratio": True,
    "task_type": "regression",
    "label_extension": ".txt",
    "labels": {"regression": "Age"},  # Define as regression task
    "target_spacing": [0.5078, 0.7917, 6.0000],
    "target_size": [256, 256, 32],
    "patch_size": [256, 256, 32],
}
```

### **Key Observations**
- **Modalities**: T1 and T2 (dual-modality)
- **Task Type**: Regression (brain age prediction)
- **Output**: Single continuous value (age)
- **Patch Size**: 256×256×32 (anisotropic)
- **Spacing**: [0.5078, 0.7917, 6.0] mm

---

## 🚨 **Identified Issues**

### **1. K-Fold Implementation Problems**

#### **Current Script Analysis**
```bash
# From run_fomo3_finetune_256_kfold_enhanced.sh
--k_folds ${TOTAL_FOLDS} \
--fold_index ${fold}
```

#### **Issues Found**
- **Dynamic Parameters**: K-fold parameters passed as command-line arguments
- **Split Logic**: No evidence of proper stratified splitting for regression
- **Validation**: K-fold results aggregation relies on external script
- **Reproducibility**: Folds may not be consistent across runs

#### **Expected Problems**
- Incorrect dataset splitting for regression tasks
- Age distribution may not be balanced across folds
- Results may not represent true cross-validation performance

### **2. TTA Mismatch Issues**

#### **Current TTA Configuration**
```bash
# From run_fomo3_finetune_256_kfold_enhanced.sh
VALIDATION_ARGS="--val_tta_enable \
  --val_tta_views 4 \
  --val_tta_offsets 3 \
  --val_tta_offset_frac 0.25"
```

#### **Training Augmentation**
```bash
--augmentation_preset basic
```

#### **Mismatch Analysis**
- **TTA**: 4 views + 3 offsets = 12 augmented versions
- **Training**: Basic Yucca augmentation preset
- **Problem**: TTA creates more variations than training augmentation
- **Impact**: Model may not generalize well to TTA variations

### **3. Complex Model Architecture**

#### **Current Fusion Parameters**
```bash
--fusion_mode fusion \
--fusion_type attention \
--modality_mapping "T1=t1,T2=t2"
```

#### **Architecture Complexity**
- **Dynamic Loading**: Model architecture determined at runtime
- **Fusion Mode**: Multiple fusion strategies available
- **Modality Mapping**: Dynamic modality-to-group mapping
- **Initialization**: Complex checkpoint loading and fusion setup

#### **Issues**
- **Maintenance**: Hard to debug and maintain
- **Performance**: Runtime overhead for dynamic configuration
- **Consistency**: Different configurations may produce different results
- **Testing**: Difficult to test all possible combinations

### **4. Data Format Inconsistency**

#### **Data Sources**
- **Training Data**: `/data/weidong/fomo-finetune/Task003_FOMO3_fusion/` (`.npy` files)
- **Inference Data**: `/data/weidong/fomo_finetune/fomo-task3/` (`.nii.gz` files)

#### **Preprocessing Pipeline**
```python
# From src/data/preprocess/fomo3_fusion.py
def process_subject(task_info):
    # Loads .nii.gz files
    images = [nib.load(mapping[name]) for name in present_names]
    
    # Preprocesses using Yucca
    preprocessed_images, _ = preprocess_case_for_training_without_label(...)
    
    # Saves as .npy files
    np.save(out_path, preprocessed_images[ch])
```

#### **Inconsistency Issues**
- **Training**: Uses preprocessed `.npy` files
- **Inference**: Expects raw `.nii.gz` files
- **Validation**: No cross-verification between formats
- **Pipeline**: Different preprocessing paths for training vs inference

---

## 🔧 **Current Dependencies**

### **Core Dependencies**
1. **Yucca Framework**: Data loading, preprocessing, augmentation
2. **PyTorch Lightning**: Training orchestration and callbacks
3. **Custom Fusion**: Attention-based multi-modal fusion
4. **Nibabel**: Medical image loading (`.nii.gz`)
5. **NumPy**: Array operations and `.npy` file handling

### **Model Dependencies**
1. **UNet-XL**: Base encoder architecture
2. **Attention Fusion**: Multi-modal feature fusion
3. **Regression Head**: Age prediction output

### **Data Dependencies**
1. **Task Config**: Centralized configuration management
2. **Preprocessing**: Yucca-based medical image preprocessing
3. **Augmentation**: Basic Yucca augmentation preset

---

## 📈 **Current Performance Metrics**

### **Training Metrics**
- **Loss Function**: MAE (Mean Absolute Error)
- **Age Normalization**: μ=61.87, σ=15.09
- **Validation**: K-fold cross-validation (5 folds)
- **TTA**: 4 views × 3 offsets = 12 augmented versions

### **Expected Issues**
- **K-Fold**: Unreliable due to incorrect splitting
- **TTA**: Performance degradation due to augmentation mismatch
- **Consistency**: Results may vary between runs

---

## 🎯 **Refactoring Priorities**

### **High Priority**
1. **Fix K-Fold**: Implement proper stratified splitting for regression
2. **Align TTA**: Limit to training augmentation scope
3. **Simplify Model**: Remove dynamic loading, hard-code architecture

### **Medium Priority**
1. **Data Pipeline**: Support both `.npy` and `.nii.gz` inputs
2. **Validation**: Cross-verify preprocessing consistency
3. **Documentation**: Clear architecture and usage instructions

### **Low Priority**
1. **Performance**: Optimize model architecture
2. **Monitoring**: Enhanced training visualization
3. **Testing**: Comprehensive test coverage

---

## 📋 **Next Steps**

1. **Review Analysis**: Confirm identified issues are accurate
2. **Approve Plan**: Review and approve implementation plan
3. **Begin Implementation**: Start with Stage 1 (Analysis & Planning)
4. **Iterative Development**: Implement stages incrementally
5. **Validation**: Test each stage before proceeding

---

**Status**: Analysis Complete  
**Next Action**: User review and approval of refactoring plan

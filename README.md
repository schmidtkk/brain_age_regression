# Task 3 Refactoring Project

## Overview

This project refactors the existing Task 3 (Brain Age Regression) implementation from the main `src/` directory into a dedicated `task3/` folder. The refactoring addresses several critical issues identified in the current implementation:

## 🚨 **Current Issues**

### 1. **K-Fold Implementation Problems**
- Incorrect dataset splitting logic
- Not true k-fold cross-validation
- Results in unreliable model evaluation

### 2. **TTA Mismatch**
- Test-time augmentation exceeds training augmentation scope
- Inconsistent between training and inference
- May lead to performance degradation

### 3. **Complex Model Architecture**
- Dynamic model loading with complex parameters
- Fusion mode/type parameters that are hard to manage
- Overly complex initialization process

### 4. **Data Format Inconsistency**
- Training uses `.npy` files
- Inference expects `.nii.gz` files
- No validation between preprocessing approaches

## 🎯 **Refactoring Goals**

### **Simplify Architecture**
- Remove dynamic loading mechanisms
- Implement hard-coded T1/T2 fusion model
- Eliminate complex fusion parameters

### **Fix Data Pipeline**
- Support both `.npy` and `.nii.gz` inputs
- Implement preprocessing validation
- Ensure consistency between formats

### **Improve Validation**
- Implement proper k-fold cross-validation
- Align TTA with training augmentations
- Provide reliable model evaluation

## 📁 **Project Structure**

```
task3/
├── IMPLEMENTATION_PLAN.md          # Detailed implementation plan
├── README.md                       # This file
├── config/                         # Configuration files
├── models/                         # Model architecture
├── data/                          # Data loading and preprocessing
├── training/                      # Training pipeline
├── inference/                     # Inference pipeline
├── utils/                         # Utility functions
└── scripts/                       # Execution scripts
```

## 🔧 **Key Changes**

### **Before (Current Implementation)**
```bash
--fusion_mode fusion \
--fusion_type attention \
--modality_mapping "T1=t1,T2=t2"
```

### **After (Refactored)**
```python
class Task3FusionModel(nn.Module):
    def __init__(self):
        # Hard-coded T1/T2 fusion architecture
        # No dynamic parameters
        # Direct modality handling
```

## 📊 **Expected Benefits**

1. **Reliability**: Consistent, reproducible results
2. **Maintainability**: Clear, documented architecture
3. **Performance**: Proper k-fold validation
4. **Flexibility**: Support for multiple input formats
5. **Simplicity**: Eliminated complex configuration

## 🚀 **Getting Started**

### **⚠️ CRITICAL REQUIREMENT: Conda Environment**
**BEFORE** running any commands or tests, **ALWAYS** activate the conda environment:

```bash
conda activate fomo
```

This is **MANDATORY** for all Task 3 development activities.

### **Development Steps**
1. **Review the Plan**: Read `IMPLEMENTATION_PLAN.md` for detailed approach
2. **Understand Current Issues**: Review the identified problems above
3. **Provide Feedback**: Answer the review questions in the plan
4. **Approval**: Once approved, implementation will begin

## 📈 **Success Metrics**

- [ ] Hard-coded fusion model loads successfully
- [ ] T1/T2 dual-modality pipeline works end-to-end
- [ ] Both `.npy` and `.nii.gz` inputs supported
- [ ] K-fold cross-validation produces correct splits
- [ ] TTA consistent with training augmentations
- [ ] No dynamic loading overhead

## 🤝 **Contributing**

This refactoring follows the project's development guidelines:
- Incremental progress over big bangs
- Learning from existing code
- Pragmatic over dogmatic
- Clear intent over clever code

## 📞 **Support**

For questions or concerns about this refactoring:
1. Review the implementation plan
2. Check the current issues documentation
3. Provide feedback on the proposed approach

---

**Status**: Ready for Review  
**Next Step**: User approval of implementation plan

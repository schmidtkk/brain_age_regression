# fomo_monai_dataloader.py
# pip install monai[all] nibabel
from __future__ import annotations

import os, re, random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from monai.data import Dataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    NormalizeIntensityd, RandAffined, RandFlipd, RandGaussianNoised, RandGaussianSmoothd,
    RandBiasFieldd, EnsureTyped, ConcatItemsd, ResizeWithPadOrCropd, MapTransform
)
from monai.transforms import MixUpD, CutMixD


class RenameKeyD(MapTransform):
    """Transform to rename dictionary keys."""
    def __init__(self, keys: Dict[str, str], allow_missing_keys: bool = False):
        """
        Args:
            keys: Dictionary mapping old_key -> new_key
            allow_missing_keys: If True, don't raise error for missing keys
        """
        super().__init__(keys=list(keys.keys()), allow_missing_keys=allow_missing_keys)
        self.key_mapping = keys
    
    def __call__(self, data):
        d = dict(data)
        for old_key, new_key in self.key_mapping.items():
            if old_key in d:
                d[new_key] = d.pop(old_key)
            elif not self.allow_missing_keys:
                raise KeyError(f"Key '{old_key}' not found in data")
        return d


# ---------------------------
# 0) Utilities: discovery & parsing
# ---------------------------

class AgeNormalizerd(MapTransform):
    """Normalize age values using standard parameters for brain age prediction."""
    def __init__(self, keys, age_mean=61.87, age_std=15.09):
        super().__init__(keys)
        self.age_mean = age_mean
        self.age_std = age_std

    def __call__(self, data):
        for key in self.keys:
            if key in data:
                data[key] = (data[key] - self.age_mean) / self.age_std
        return data


def _read_age_from_label(label_file: Path) -> Optional[float]:
    """Parse the first number found in label.txt as age."""
    try:
        txt = label_file.read_text(encoding="utf-8")
        match = re.search(r"[-+]?\d*\.?\d+", txt)
        return float(match.group(0)) if match else None
    except Exception as e:
        raise ValueError(f"Error reading age from {label_file}: {e}")


def discover_cases(
    root_preprocessed: str | Path,
    modalities: Sequence[str] = ("t1", "t2"),
    session_glob: str = "ses_*",
    label_filename: str = "label.txt",
    allow_missing_label: bool = False,
    allow_missing_modalities: bool = False,
    root_labels: str | Path | None = None,
) -> List[Dict]:
    """Auto-discover cases under the specified directory."""
    root = Path(root_preprocessed)
    if not root.exists():
        raise FileNotFoundError(f"root_preprocessed not found: {root}")

    labels_root = Path(root_labels) if root_labels else root
    items = []

    # Try FOMO3 format first (FOMO3_sub_* directories with files directly in them)
    fomo3_dirs = list(root.glob("FOMO3_sub_*"))
    if fomo3_dirs:
        for sub_dir in fomo3_dirs:
            if not sub_dir.is_dir():
                continue
            
            record = {"case_id": sub_dir.name, "session": "main"}
            
            # Look for label file directly in the subject directory
            label_file = sub_dir / label_filename
            age = _read_age_from_label(label_file) if label_file.exists() else None
            
            # Look for modality files with .npy extension
            for modality in modalities:
                # Try both .npy and .nii.gz extensions
                modality_file_npy = sub_dir / f"{modality.upper()}.npy"
                modality_file_nii = sub_dir / f"{modality}.nii.gz"
                
                if modality_file_npy.exists():
                    record[modality] = str(modality_file_npy)
                elif modality_file_nii.exists():
                    record[modality] = str(modality_file_nii)
                elif not allow_missing_modalities:
                    break
            else:
                if age is not None:
                    record["age"] = age
                elif allow_missing_label:
                    # Add default age for missing labels when allowed
                    record["age"] = 50.0  # Default age for pipeline testing
                else:
                    continue  # Skip records without age when not allowed
                items.append(record)
    else:
        # Fall back to standard BIDS format (sub_*/ses_* structure)
        for sub_dir in root.glob("sub_*"):
            if not sub_dir.is_dir():
                continue

            for ses_dir in sub_dir.glob(session_glob):
                record = {"case_id": sub_dir.name, "session": ses_dir.name}
                
                # Look for label file in the corresponding session directory in labels_root
                label_file = labels_root / sub_dir.name / ses_dir.name / label_filename
                age = _read_age_from_label(label_file) if label_file.exists() else None
                
                for modality in modalities:
                    modality_file = ses_dir / f"{modality}.nii.gz"
                    if modality_file.exists():
                        record[modality] = str(modality_file)
                    elif not allow_missing_modalities:
                        break
                else:
                    if age is not None:
                        record["age"] = age
                    elif allow_missing_label:
                        # Add default age for missing labels when allowed
                        record["age"] = 50.0  # Default age for pipeline testing
                    else:
                        continue  # Skip records without age when not allowed
                    items.append(record)

    if not items:
        raise RuntimeError(f"No valid cases found under: {root}")
    return items


def split_train_val(
    items: List[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
    group_by: str = "case_id",
) -> Tuple[List[Dict], List[Dict]]:
    """
    Simple subject-level split:
    - group by 'case_id' to avoid leakage across sessions.
    - returns (train_items, val_items)
    """
    rng = random.Random(seed)
    # unique subjects
    subjects = sorted({it[group_by] for it in items})
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_ratio)))
    val_subjects = set(subjects[:n_val])

    train_items = [it for it in items if it[group_by] not in val_subjects]
    val_items = [it for it in items if it[group_by] in val_subjects]
    return train_items, val_items


# ---------------------------
# 1) Transforms (train / val / infer)
# ---------------------------

def _concat_modalities(name_out: str = "image", keys=("t1", "t2")):
    # Stack multiple modalities along channel dim => data[name_out]: [C, D, H, W]
    return ConcatItemsd(keys=list(keys), name=name_out, dim=0)

def make_val_transforms(
    keys: Sequence[str] = ("t1", "t2"),
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    out_key: str = "image",
    with_label_key: Optional[str] = "label",
):
    img_keys = list(keys)
    tf = [
        LoadImaged(keys=img_keys),
        EnsureChannelFirstd(keys=img_keys),
        Orientationd(keys=img_keys, axcodes="RAS"),
        Spacingd(keys=img_keys, pixdim=target_spacing, mode=("bilinear",) * len(img_keys)),
        NormalizeIntensityd(keys=img_keys, nonzero=True, channel_wise=True),
        ResizeWithPadOrCropd(keys=img_keys, spatial_size=patch_size),
        _concat_modalities(name_out=out_key, keys=img_keys),
    ]
    
    # Add key renaming transform if label key is provided and different from "age"
    if with_label_key and with_label_key != "age":
        tf.append(RenameKeyD(keys={"age": with_label_key}, allow_missing_keys=True))
    
    tf.append(EnsureTyped(keys=[out_key] + ([with_label_key if with_label_key else "age"])))

    # Add age normalization transform if label key is present
    if with_label_key:
        tf.append(AgeNormalizerd(keys=[with_label_key]))
    else:
        tf.append(AgeNormalizerd(keys=["age"]))

    return Compose(tf)

def make_infer_transforms(
    keys: Sequence[str] = ("t1", "t2"),
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    out_key: str = "image",
):
    return make_val_transforms(keys, target_spacing, patch_size, out_key, with_label_key=None)

def make_train_transforms(
    keys: Sequence[str] = ("t1", "t2"),
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    out_key: str = "image",
    with_label_key: str = "label",
):
    img_keys = list(keys)
    tf = [
        LoadImaged(keys=img_keys),
        EnsureChannelFirstd(keys=img_keys),
        Orientationd(keys=img_keys, axcodes="RAS"),
        Spacingd(keys=img_keys, pixdim=target_spacing, mode=("bilinear",) * len(img_keys)),
        NormalizeIntensityd(keys=img_keys, nonzero=True, channel_wise=True),

        # Spatial (synchronized across modalities)
        RandAffined(
            keys=img_keys, prob=0.5,
            rotate_range=(0.087, 0.087, 0.087),  # ~5 degrees
            translate_range=(3, 3, 3),           # voxels
            scale_range=(0.05, 0.05, 0.05),
            mode=("bilinear",) * len(img_keys),
        ),
        RandFlipd(keys=img_keys, prob=0.5, spatial_axis=0),  # LR flip

        # Intensity / noise / smooth / bias
        RandBiasFieldd(keys=img_keys, prob=0.3, coeff_range=(0.0, 0.3)),
        RandGaussianNoised(keys=img_keys, prob=0.3, mean=0.0, std=0.01),
        RandGaussianSmoothd(keys=img_keys, prob=0.2, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),

        # Size harmonization
        ResizeWithPadOrCropd(keys=img_keys, spatial_size=patch_size),

        _concat_modalities(name_out=out_key, keys=img_keys),
    ]
    
    # Add key renaming transform if label key is provided and different from "age"
    if with_label_key and with_label_key != "age":
        tf.append(RenameKeyD(keys={"age": with_label_key}, allow_missing_keys=True))
    
    tf.append(EnsureTyped(keys=[out_key, with_label_key]))

    # Add age normalization transform
    tf.append(AgeNormalizerd(keys=[with_label_key]))

    return Compose(tf)


# ---------------------------
# 2) DataLoaders + optional batch-level MixUp/CutMix
# ---------------------------

def make_loaders(
    train_items: List[Dict],
    val_items: List[Dict],
    batch_size: int = 4,
    num_workers: int = 4,
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    img_keys: Sequence[str] = ("t1", "t2"),
    label_key: str = "label",
):
    train_tf = make_train_transforms(img_keys, target_spacing, patch_size, out_key="image", with_label_key=label_key)
    val_tf   = make_val_transforms  (img_keys, target_spacing, patch_size, out_key="image", with_label_key=label_key)
    train_ds = Dataset(data=train_items, transform=train_tf)
    val_ds   = Dataset(data=val_items,   transform=val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None
    )
    return train_loader, val_loader


class BatchAug:
    """
    Optional batch-level MixUp / CutMix for regression.
    Use just before feeding the batch into the model.
    """
    def __init__(self, batch_size: int, use_mixup: bool = True, use_cutmix: bool = False,
                 alpha_mix: float = 0.2, alpha_cut: float = 1.0):
        self.mixup = MixUpD(keys=["image"], batch_size=batch_size, alpha=alpha_mix) if use_mixup else None
        self.cutmx = CutMixD(keys=["image"], batch_size=batch_size, alpha=alpha_cut) if use_cutmix else None

    def __call__(self, batch: Dict) -> Dict:
        # Ensure label key "label" exists for label mixing
        if self.mixup is not None:
            batch = self.mixup(batch, label_keys=["label"])
        if self.cutmx is not None:
            batch = self.cutmx(batch, label_keys=["label"])
        return batch


# ---------------------------
# 3) Inference loader (no labels)
# ---------------------------

def make_infer_loader(
    infer_items: List[Dict],
    batch_size: int = 1,
    num_workers: int = 2,
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    img_keys: Sequence[str] = ("t1", "t2"),
):
    tf = make_infer_transforms(img_keys, target_spacing, patch_size, out_key="image")
    ds = Dataset(data=infer_items, transform=tf)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None
    )


# ---------------------------
# 4) Minimal usage example
# ---------------------------

if __name__ == "__main__":
    # Dataset structure: separate directories for preprocessed images and labels
    ROOT_PREPROCESSED = "/data/weidong/fomo_finetune/fomo-task3/preprocessed"
    ROOT_LABELS = "/data/weidong/fomo_finetune/fomo-task3/labels"

    # 1) Auto-discover all cases
    all_items = discover_cases(
        root_preprocessed=ROOT_PREPROCESSED,
        root_labels=ROOT_LABELS,
        modalities=("t1", "t2")
    )
    print(f"Discovered items: {len(all_items)} (example:)")
    print({k: all_items[0][k] for k in ("case_id", "session", "t1", "t2", "age") if k in all_items[0]})

    # 2) Split train/val by unique subject (case_id)
    train_items, val_items = split_train_val(all_items, val_ratio=0.2, seed=2025)

    # 3) Build loaders
    target_spacing = (1.0, 1.0, 1.0)
    patch_size     = (128, 128, 128)
    train_loader, val_loader = make_loaders(
        train_items, val_items,
        batch_size=4, num_workers=4,
        target_spacing=target_spacing, patch_size=patch_size,
        img_keys=("t1", "t2"), label_key="age"
    )

    # 4) Batch-level MixUp (optionally enable CutMix too)
    batch_aug = BatchAug(batch_size=4, use_mixup=True, use_cutmix=False, alpha_mix=0.2)

    # 5) Iterate
    for batch in train_loader:
        # apply batch-level augmentation
        batch = batch_aug(batch)
        x = batch["image"].float()  # [B, 2, D, H, W]
        y = batch["label"].float()    # [B]
        print(x.shape, y.shape)
        break

    # Inference loader (no labels):
    infer_items = [{k: it[k] for k in ("t1", "t2", "case_id", "session")} for it in val_items]
    infer_loader = make_infer_loader(
        infer_items, batch_size=1, target_spacing=target_spacing, patch_size=patch_size
    )
    for batch in infer_loader:
        xi = batch["image"].float()  # [B, 2, D, H, W]
        print("infer", xi.shape)
        break

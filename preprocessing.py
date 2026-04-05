"""
preprocessing.py
----------------
Handles all data loading and augmentation for X-ray bone classification.
Expects folder structure:
    data/
        XR_Train/
            ELBOW_ALL/
            FINGER_ALL/
            ...
        XR_valid/
            ELBOW_VALID/
            FINGER_VALID/
            ...
"""

import os
from PIL import Image, UnidentifiedImageError
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ── Constants ──────────────────────────────────────────────────────────────────

IMAGE_SIZE  = 128       # good balance for a custom CNN (can increase to 224 later)
BATCH_SIZE  = 32
NUM_WORKERS = 0       # set to 0 if you're on Windows and get errors

# X-ray specific normalization (grayscale: single mean & std)
# These values work well for medical X-ray images
XRAY_MEAN = [0.5]
XRAY_STD  = [0.5]


# ── Transforms ─────────────────────────────────────────────────────────────────

def get_train_transforms():
    """
    Augmentation pipeline for training.
    X-rays stay grayscale (1 channel) — no need to convert to RGB
    since we are building our own model and can define the input channels.
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),   # keep as 1-channel grayscale
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),                         # [0,255] -> [0.0, 1.0]
        transforms.Normalize(mean=XRAY_MEAN, std=XRAY_STD),  # -> [-1.0, 1.0]
    ])


def get_val_transforms():
    """
    No augmentation for validation — only resize + normalize.
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=XRAY_MEAN, std=XRAY_STD),
    ])


def _resolve_split_dir(data_dir: str, split_name: str, candidates):
    """
    Resolve split directory names to support slight naming differences
    (e.g., train vs XR_Train, val vs XR_valid).
    """
    for name in candidates:
        path = os.path.join(data_dir, name)
        if os.path.isdir(path):
            return path

    available = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    raise FileNotFoundError(
        f"Could not find '{split_name}' directory under '{data_dir}'. "
        f"Tried: {candidates}. Found: {available}"
    )


def _normalize_class_name(class_name: str):
    """
    Normalize class folder names so train/val labels match.
    Example: ELBOW_ALL -> ELBOW, ELBOW_VALID -> ELBOW
    """
    for suffix in ("_ALL", "_VALID", "_TRAIN", "_VAL"):
        if class_name.endswith(suffix):
            return class_name[: -len(suffix)]
    return class_name


def _is_valid_image_file(path: str):
    """
    Return True only for image files PIL can actually parse.
    This prevents training crashes due to corrupted files.
    """
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


# ── Datasets & DataLoaders ─────────────────────────────────────────────────────

def get_datasets(data_dir: str):
    """
    Load train and val datasets from disk using ImageFolder.

    Args:
        data_dir: path to the root data folder

    Returns:
        dict with keys 'train' and 'val', each an ImageFolder dataset
    """
    train_dir = _resolve_split_dir(data_dir, "train", ("XR_Train", "train", "Train"))
    val_dir   = _resolve_split_dir(data_dir, "val", ("XR_valid", "XR_Valid", "val", "valid", "Val", "Valid"))

    datasets_dict = {
        "train": datasets.ImageFolder(
            train_dir,
            transform=get_train_transforms(),
            is_valid_file=_is_valid_image_file,
        ),
        "val": datasets.ImageFolder(
            val_dir,
            transform=get_val_transforms(),
            is_valid_file=_is_valid_image_file,
        ),
    }

    train_classes = [_normalize_class_name(c) for c in datasets_dict["train"].classes]
    val_classes = [_normalize_class_name(c) for c in datasets_dict["val"].classes]
    if sorted(train_classes) != sorted(val_classes):
        raise ValueError(
            "Train/val class folders do not match after normalization. "
            f"Train: {train_classes}, Val: {val_classes}"
        )

    return datasets_dict


def get_dataloaders(data_dir: str, batch_size: int = BATCH_SIZE):
    """
    Build DataLoaders for train and val splits.

    Args:
        data_dir:   path to root data folder
        batch_size: number of images per batch

    Returns:
        dataloaders: dict with keys 'train' and 'val'
        class_names: list of class names in index order
    """
    datasets_dict = get_datasets(data_dir)

    dataloaders = {
        "train": DataLoader(
            datasets_dict["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        ),
        "val": DataLoader(
            datasets_dict["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        ),
    }

    class_names = [_normalize_class_name(c) for c in datasets_dict["train"].classes]
    return dataloaders, class_names


# ── Quick sanity check ─────────────────────────────────────────────────────────

def inspect_data(data_dir: str):
    """
    Print dataset stats — run this once to verify everything loaded correctly.
    Also checks that a single batch loads and prints its shape.
    """
    datasets_dict = get_datasets(data_dir)

    for split, dataset in datasets_dict.items():
        print(f"\n[{split.upper()}]")
        print(f"  Total images : {len(dataset)}")
        normalized_classes = [_normalize_class_name(c) for c in dataset.classes]
        print(f"  Classes ({len(normalized_classes)}): {normalized_classes}")
        counts = {}
        for _, label in dataset.samples:
            cls = _normalize_class_name(dataset.classes[label])
            counts[cls] = counts.get(cls, 0) + 1
        for cls, count in sorted(counts.items()):
            print(f"    {cls:<20} {count} images")

    # Load one batch and print shape so you can confirm input_channels=1
    dataloaders, _ = get_dataloaders(data_dir)
    images, labels = next(iter(dataloaders["train"]))
    print("\n[BATCH SHAPE]")
    print(f"  images : {images.shape}   <- (batch, channels, H, W)")
    print(f"  labels : {labels.shape}")
    print(f"  input_channels to pass to your model: {images.shape[1]}")


if __name__ == "__main__":
    # Run directly to verify your data is loading correctly:
    # python preprocessing.py
    DATA_DIR = "data"   # change this to your actual path
    inspect_data(DATA_DIR)
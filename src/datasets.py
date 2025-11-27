from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_transforms(
    train: bool = True,
    normalize_mean: Tuple[float, float, float] = MEAN,
    normalize_std: Tuple[float, float, float] = STD,
    random_crop: bool = True,
    random_flip: bool = True,
) -> transforms.Compose:
    """
    Build torchvision transforms for CIFAR-10.

    Args:
        train: Whether to include augmentation.
        normalize_mean: Mean for normalization.
        normalize_std: Std for normalization.
        random_crop: Apply RandomCrop with padding.
        random_flip: Apply RandomHorizontalFlip.

    Returns:
        A composed transform.
    """
    aug = []
    if train:
        if random_crop:
            aug.append(transforms.RandomCrop(32, padding=4))
        if random_flip:
            aug.append(transforms.RandomHorizontalFlip())
    aug.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(normalize_mean, normalize_std),
        ]
    )
    return transforms.Compose(aug)


def get_dataloaders(
    data_dir: str | Path,
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    normalize_mean: Tuple[float, float, float] = MEAN,
    normalize_std: Tuple[float, float, float] = STD,
    random_crop: bool = True,
    random_flip: bool = True,
    download: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test dataloaders for CIFAR-10.

    Args:
        data_dir: Directory for storing CIFAR-10 data.
        batch_size: Batch size.
        num_workers: DataLoader workers.
        normalize_mean: Mean for normalization.
        normalize_std: Std for normalization.
        random_crop: Enable RandomCrop augmentation.
        random_flip: Enable RandomHorizontalFlip augmentation.
        download: Download dataset if missing.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    data_path = Path(data_dir)
    train_transform = get_transforms(
        train=True,
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
        random_crop=random_crop,
        random_flip=random_flip,
    )
    test_transform = get_transforms(
        train=False,
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
    )

    full_train = datasets.CIFAR10(
        root=data_path, train=True, transform=train_transform, download=download
    )

    val_split = 5000
    train_split = len(full_train) - val_split
    train_set, val_set = torch.utils.data.random_split(
        full_train,
        [train_split, val_split],
        generator=torch.Generator().manual_seed(42),
    )

    test_set = datasets.CIFAR10(
        root=data_path, train=False, transform=test_transform, download=download
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    return train_loader, val_loader, test_loader

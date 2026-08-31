"""CIFAR-10 loading with preprocessing, normalization, and augmentation."""

from typing import Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import config


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform).

    Training uses random crop, horizontal flip, and light color jitter so the
    model sees more varied views of each image. Evaluation only resizes and
    normalizes so metrics reflect true test performance.
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(config.IMAGE_SIZE, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(config.CIFAR10_MEAN, config.CIFAR10_STD),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.15)),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(config.CIFAR10_MEAN, config.CIFAR10_STD),
        ]
    )
    return train_transform, eval_transform


def get_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    val_split: float = config.VAL_SPLIT,
    num_workers: int = config.NUM_WORKERS,
    seed: int = config.SEED,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Download CIFAR-10 and return train / validation / test loaders."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_transform, eval_transform = build_transforms()

    train_full = datasets.CIFAR10(
        root=str(config.DATA_DIR),
        train=True,
        download=True,
        transform=train_transform,
    )
    val_source = datasets.CIFAR10(
        root=str(config.DATA_DIR),
        train=True,
        download=True,
        transform=eval_transform,
    )
    test_set = datasets.CIFAR10(
        root=str(config.DATA_DIR),
        train=False,
        download=True,
        transform=eval_transform,
    )

    generator = torch.Generator().manual_seed(seed)
    n_total = len(train_full)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val
    perm = torch.randperm(n_total, generator=generator).tolist()
    train_set = Subset(train_full, perm[:n_train])
    val_set = Subset(val_source, perm[n_train:])

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader

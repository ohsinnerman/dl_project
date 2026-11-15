"""Data pipeline for Oxford 102 Flowers.

Official splits (Nilsback & Zisserman, 2008):
    train: 10 images / class  (1,020)
    val:   10 images / class  (1,020)
    test:  rest               (6,149)

torchvision downloads the dataset automatically on first use (~330 MB).
"""
from __future__ import annotations

import random
from typing import Iterable, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .classes import CLASS_NAMES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(img_size: int = 224, augment: str = "strong"):
    """Return (train_tf, eval_tf).

    augment:
        "none"   -> resize + center crop only (ablation baseline)
        "basic"  -> random resized crop + horizontal flip
        "strong" -> basic + rotation + brightness/contrast/saturation jitter.

    NOTE: we deliberately do NOT jitter hue. Colour is one of the most
    discriminative cues between flower species (e.g. orange vs pink-yellow
    dahlia), so hue jitter destroys label information. This is discussed
    in the report.
    """
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize,
    ])
    if augment == "none":
        return eval_tf, eval_tf

    train_ops = [
        transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
    ]
    if augment == "strong":
        train_ops += [
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.0),
        ]
    train_ops += [transforms.ToTensor(), normalize]
    if augment == "strong":
        train_ops.append(transforms.RandomErasing(p=0.25))
    return transforms.Compose(train_ops), eval_tf


class _FakeFlowers(Dataset):
    """Tiny random-image stand-in used by --smoke to check the pipeline
    without downloading anything. Labels are deterministic per index."""

    def __init__(self, n: int, num_classes: int, transform, seed: int = 0):
        self.n, self.num_classes, self.transform = n, num_classes, transform
        self.seed = seed
        self._labels = [i % num_classes for i in range(n)]

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        from PIL import Image
        g = torch.Generator().manual_seed(self.seed * 100003 + idx)
        arr = (torch.rand(3, 64, 64, generator=g) * 255).byte().permute(1, 2, 0).numpy()
        img = Image.fromarray(arr)
        return self.transform(img), self._labels[idx]


def _labels_of(ds) -> list[int]:
    if isinstance(ds, Subset):
        base = _labels_of(ds.dataset)
        return [base[i] for i in ds.indices]
    if hasattr(ds, "_labels"):
        return list(ds._labels)
    raise AttributeError("cannot read labels from dataset")


def get_labels(ds) -> list[int]:
    return _labels_of(ds)


class Remap(Dataset):
    """Wrap a dataset and remap labels (used for the open-world split where
    held-out classes are removed and the remaining labels made contiguous)."""

    def __init__(self, ds, mapping: dict[int, int]):
        self.ds, self.mapping = ds, mapping
        self._labels = [mapping[l] for l in _labels_of(ds)]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, self.mapping[y]


def filter_classes(ds, keep: Iterable[int]):
    keep = set(keep)
    idx = [i for i, l in enumerate(_labels_of(ds)) if l in keep]
    return Subset(ds, idx)


def load_split(split: str, transform, root: str = "data", smoke: bool = False):
    if smoke:
        n = {"train": 204, "val": 102, "test": 204}[split]
        return _FakeFlowers(n, len(CLASS_NAMES), transform, seed={"train": 0, "val": 1, "test": 2}[split])
    return datasets.Flowers102(root=root, split=split, transform=transform, download=True)


def holdout_classes(num_holdout: int, seed: int = 0, num_classes: int = 102) -> list[int]:
    rng = random.Random(seed)
    return sorted(rng.sample(range(num_classes), num_holdout))


def get_dataloaders(
    root: str = "data",
    img_size: int = 224,
    batch_size: int = 32,
    augment: str = "strong",
    num_workers: int = 2,
    exclude_classes: Sequence[int] | None = None,
    trainval: bool = False,
    smoke: bool = False,
):
    """Build train / val / test loaders.

    exclude_classes: classes removed from all splits and labels remapped to
        0..K-1 (used by the open-world experiment).
    trainval: train on train+val (more data for the final demo model);
        validation is then done on val anyway (optimistic, so only use this
        for the deployed model, never for reported numbers).
    """
    train_tf, eval_tf = build_transforms(img_size, augment)
    train = load_split("train", train_tf, root, smoke)
    val = load_split("val", eval_tf, root, smoke)
    test = load_split("test", eval_tf, root, smoke)
    if trainval:
        val_aug = load_split("val", train_tf, root, smoke)
        train = torch.utils.data.ConcatDataset([train, val_aug])
        train._labels = _labels_of(train.datasets[0]) + _labels_of(train.datasets[1])

    class_names = list(CLASS_NAMES)
    if exclude_classes:
        keep = [c for c in range(len(CLASS_NAMES)) if c not in set(exclude_classes)]
        mapping = {old: new for new, old in enumerate(keep)}
        train = Remap(filter_classes(train, keep), mapping)
        val = Remap(filter_classes(val, keep), mapping)
        test = Remap(filter_classes(test, keep), mapping)
        class_names = [CLASS_NAMES[c] for c in keep]

    pin = torch.cuda.is_available()
    mk = lambda ds, shuffle, drop: DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=pin, drop_last=drop, persistent_workers=num_workers > 0,
    )
    return (
        mk(train, True, True),
        mk(val, False, False),
        mk(test, False, False),
        class_names,
    )

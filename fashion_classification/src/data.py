"""Datasets for the fashion project.

1. Fashion-MNIST (Xiao et al., 2017): the classic benchmark
   70,000 grayscale 28x28 images, 10 classes. Auto-downloaded by torchvision.
   Split: 54,000 train / 6,000 val (held out from the official train set) / 10,000 test.

2. Fashion Product Images (Small) (Aggarwal, Kaggle 2019): real catalogue photos
   ~44,000 colour product photos from Myntra with rich metadata
   (articleType, baseColour, gender, usage, season ...). Used for the
   multi-task "FashionLens" model, visual search and the demo app.
   Kaggle: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
   Found automatically under /kaggle/input or ./data; otherwise downloaded with kagglehub.

Every dataset item is (image_tensor, labels) where labels is a LongTensor of
shape (num_tasks,) and -100 marks "unknown / not used" for that task.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

IGNORE = -100
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FMNIST_MEAN, FMNIST_STD = (0.2860,), (0.3530,)

FMNIST_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                  "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

PRODUCT_TASKS = ["articleType", "baseColour", "gender", "usage", "season"]
# minimum number of images for a class to be kept, per task
PRODUCT_MIN_COUNT = {"articleType": 150, "baseColour": 300, "gender": 100, "usage": 100, "season": 100}


# ---------------------------------------------------------------------------
# transforms
# ---------------------------------------------------------------------------
class PadToSquare:
    """Product photos are 60x80 portraits on white; pad (not stretch) to square."""

    def __init__(self, fill=255):
        self.fill = fill

    def __call__(self, img):
        w, h = img.size
        s = max(w, h)
        return ImageOps.pad(img, (s, s), color=(self.fill,) * len(img.getbands()))


def fmnist_transforms(in_chans: int, img_size: int, augment: str):
    """in_chans=1 for models trained from scratch on 28x28; 3 for ImageNet-pretrained."""
    if in_chans == 1:
        norm = transforms.Normalize(FMNIST_MEAN, FMNIST_STD)
        base = [transforms.Resize(img_size)] if img_size != 28 else []
        ev = transforms.Compose(base + [transforms.ToTensor(), norm])
        if augment == "none":
            return ev, ev
        tr = base + [transforms.RandomCrop(img_size, padding=2), transforms.RandomHorizontalFlip(),
                     transforms.ToTensor(), norm]
        if augment == "strong":
            tr.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))
        return transforms.Compose(tr), ev
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ev = transforms.Compose([transforms.Resize(img_size), transforms.Grayscale(3),
                             transforms.ToTensor(), norm])
    if augment == "none":
        return ev, ev
    tr = [transforms.Resize(img_size), transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
          transforms.RandomHorizontalFlip(), transforms.Grayscale(3), transforms.ToTensor(), norm]
    if augment == "strong":
        tr.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))
    return transforms.Compose(tr), ev


def product_transforms(img_size: int, augment: str):
    """No hue/saturation jitter: colour is one of the labels we predict."""
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ev = transforms.Compose([PadToSquare(), transforms.Resize(img_size), transforms.ToTensor(), norm])
    if augment == "none":
        return ev, ev
    tr = [PadToSquare(), transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
          transforms.RandomHorizontalFlip()]
    if augment == "strong":
        tr += [transforms.RandomRotation(10, fill=255),
               transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    tr += [transforms.ToTensor(), norm]
    if augment == "strong":
        tr.append(transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)))
    return transforms.Compose(tr), ev


# ---------------------------------------------------------------------------
# Fashion-MNIST
# ---------------------------------------------------------------------------
class _WithTaskLabels(Dataset):
    """Wrap a single-label dataset so labels become a (1,) LongTensor."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, torch.tensor([int(y)])


class _FakeImages(Dataset):
    """Random images for --smoke runs (no download)."""

    def __init__(self, n, num_classes, transform, mode="L", size=(28, 28), seed=0):
        self.n, self.k, self.tf, self.mode, self.size, self.seed = n, num_classes, transform, mode, size, seed
        self.targets = [i % num_classes for i in range(n)]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 100003 + i)
        c = 1 if self.mode == "L" else 3
        arr = (rng.random((self.size[1], self.size[0], c)) * 255).astype("uint8")
        img = Image.fromarray(arr[..., 0] if c == 1 else arr, self.mode)
        return self.tf(img), self.targets[i]


def get_fmnist(root="data", in_chans=1, img_size=28, augment="strong", val_size=6000,
               seed=42, smoke=False):
    train_tf, eval_tf = fmnist_transforms(in_chans, img_size, augment)
    if smoke:
        tr = _FakeImages(400, 10, train_tf, seed=0)
        va = _FakeImages(100, 10, eval_tf, seed=1)
        te = _FakeImages(200, 10, eval_tf, seed=2)
        return _WithTaskLabels(tr), _WithTaskLabels(va), _WithTaskLabels(te)
    full_tr = datasets.FashionMNIST(root, train=True, download=True, transform=train_tf)
    full_ev = datasets.FashionMNIST(root, train=True, download=True, transform=eval_tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=eval_tf)
    idx = list(range(len(full_tr)))
    random.Random(seed).shuffle(idx)
    val_idx, tr_idx = idx[:val_size], idx[val_size:]
    return (_WithTaskLabels(Subset(full_tr, tr_idx)), _WithTaskLabels(Subset(full_ev, val_idx)),
            _WithTaskLabels(test))


# ---------------------------------------------------------------------------
# Fashion Product Images (Small)
# ---------------------------------------------------------------------------
def _has_images(d: Path) -> bool:
    return d.is_dir() and any(d.glob("*.jpg"))


def find_products_root(root: str | None = None, allow_download: bool = True):
    """Return (styles_csv, images_dir). Searches `root`, ./data, /kaggle/input,
    then falls back to kagglehub.dataset_download."""
    candidates = [Path(p) for p in [root, "data", "/kaggle/input"] if p]
    for base in candidates:
        if not base.exists():
            continue
        for csv in sorted(base.rglob("styles.csv")):
            if root is None and "_fake_products" in csv.parts:
                continue  # never pick up the --smoke dataset by accident
            for img_dir in [csv.parent / "images", csv.parent.parent / "images"]:
                if _has_images(img_dir):
                    return csv, img_dir
    if allow_download:
        try:
            import kagglehub
        except ImportError as e:
            raise SystemExit("Fashion Product Images not found. On Kaggle: Add Input -> "
                             "'paramaggarwal/fashion-product-images-small'. Elsewhere: pip install kagglehub") from e
        path = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")
        return find_products_root(path, allow_download=False)
    raise SystemExit("could not find styles.csv + images/ for Fashion Product Images")


def load_products_table(csv_path, images_dir, tasks=PRODUCT_TASKS, min_count=None, seed=42):
    """Read styles.csv, drop rows without an image or with a rare articleType,
    build label vocabularies, and make a stratified 70/15/15 split."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    min_count = {**PRODUCT_MIN_COUNT, **(min_count or {})}
    df = pd.read_csv(csv_path, on_bad_lines="skip")
    df["id"] = df["id"].astype(str)
    have = {p.stem for p in Path(images_dir).glob("*.jpg")}
    df = df[df["id"].isin(have)].copy()
    main = tasks[0]
    df = df.dropna(subset=[main])
    vc = df[main].value_counts()
    df = df[df[main].isin(vc[vc >= min_count[main]].index)].reset_index(drop=True)

    vocabs = {}
    for t in tasks:
        vc = df[t].dropna().value_counts()
        vocabs[t] = sorted(vc[vc >= min_count.get(t, 100)].index.tolist())

    tr, rest = train_test_split(df, test_size=0.30, stratify=df[main], random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest[main], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True), vocabs


class ProductDataset(Dataset):
    def __init__(self, df, images_dir, vocabs, tasks, transform):
        self.df, self.dir, self.tasks, self.tf = df, Path(images_dir), tasks, transform
        self.maps = {t: {v: i for i, v in enumerate(vocabs[t])} for t in tasks}
        self.labels = torch.tensor([[self.maps[t].get(v, IGNORE) for t, v in zip(tasks, row)]
                                    for row in df[tasks].itertuples(index=False)], dtype=torch.long)

    def __len__(self):
        return len(self.df)

    def path(self, i):
        return self.dir / f"{self.df.iloc[i]['id']}.jpg"

    def __getitem__(self, i):
        img = Image.open(self.path(i)).convert("RGB")
        return self.tf(img), self.labels[i]


def make_fake_products(out_dir: str, n=600, seed=0):
    """Create a tiny synthetic copy of the Kaggle layout (styles.csv + images/)
    so --smoke can test the real parsing code path."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    out = Path(out_dir); (out / "images").mkdir(parents=True, exist_ok=True)
    types = ["Tshirts", "Shirts", "Jeans", "Sports Shoes", "Handbags", "Watches", "Dresses", "Sandals"]
    colours = ["Black", "White", "Blue", "Red", "Grey"]
    rows = []
    for i in range(n):
        pid = 10000 + i
        arr = (rng.random((80, 60, 3)) * 255).astype("uint8")
        Image.fromarray(arr).save(out / "images" / f"{pid}.jpg")
        rows.append({"id": pid, "gender": rng.choice(["Men", "Women", "Unisex"]), "masterCategory": "Apparel",
                     "subCategory": "Topwear", "articleType": types[i % len(types)],
                     "baseColour": rng.choice(colours), "season": rng.choice(["Summer", "Fall", "Winter"]),
                     "year": 2012, "usage": rng.choice(["Casual", "Sports", "Formal"]),
                     "productDisplayName": f"Fake product {i}"})
    pd.DataFrame(rows).to_csv(out / "styles.csv", index=False)
    return out


def get_products(root=None, img_size=224, augment="strong", tasks=PRODUCT_TASKS, seed=42, smoke=False):
    if smoke:
        root = make_fake_products("data/_fake_products")
        min_count = {t: 10 for t in tasks}
    else:
        min_count = None
    csv, img_dir = find_products_root(root)
    tr, va, te, vocabs = load_products_table(csv, img_dir, tasks, min_count, seed)
    train_tf, eval_tf = product_transforms(img_size, augment)
    mk = lambda df, tf: ProductDataset(df, img_dir, vocabs, tasks, tf)
    return mk(tr, train_tf), mk(va, eval_tf), mk(te, eval_tf), vocabs, str(img_dir)


# ---------------------------------------------------------------------------
def make_loader(ds, batch_size, shuffle, workers, drop_last=False):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      persistent_workers=workers > 0)


def get_data(dataset: str, *, root="data", img_size=224, augment="strong", tasks=None,
             in_chans=3, batch_size=64, workers=2, seed=42, smoke=False):
    """Unified entry point -> (train_dl, val_dl, test_dl, task_specs, info)
    task_specs: list of (task_name, class_names)."""
    if dataset == "fmnist":
        tr, va, te = get_fmnist(root, in_chans, img_size, augment, seed=seed, smoke=smoke)
        specs = [("category", FMNIST_CLASSES)]
        info = {"mean": FMNIST_MEAN if in_chans == 1 else IMAGENET_MEAN,
                "std": FMNIST_STD if in_chans == 1 else IMAGENET_STD}
    elif dataset == "products":
        tasks = tasks or PRODUCT_TASKS
        tr, va, te, vocabs, img_dir = get_products(None if root == "data" else root, img_size, augment,
                                                   tasks, seed, smoke)
        specs = [(t, vocabs[t]) for t in tasks]
        info = {"mean": IMAGENET_MEAN, "std": IMAGENET_STD, "images_dir": img_dir}
    else:
        raise ValueError(dataset)
    return (make_loader(tr, batch_size, True, workers, drop_last=True),
            make_loader(va, batch_size * 2, False, workers),
            make_loader(te, batch_size * 2, False, workers), specs, info)

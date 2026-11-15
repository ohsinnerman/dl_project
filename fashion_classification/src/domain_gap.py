"""Domain-gap study: does a Fashion-MNIST model work on real product photos?

Fashion-MNIST images are 28x28, grayscale, centred, white-on-black. Real
catalogue photos are colour, high resolution, dark-on-white. We take product
photos whose articleType maps to a Fashion-MNIST class, convert them to the
Fashion-MNIST style (grayscale -> pad -> 28x28 -> invert) and measure the
accuracy of the benchmark model. Optionally we compare with the model
trained on real photos (its articleType prediction mapped to the same 10 groups).

    python -m src.domain_gap --fmnist-ckpt outputs/f02_cnn/best.pt \
                             --products-ckpt outputs/p03_convnext_tiny_multitask/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from .data import FMNIST_CLASSES, IMAGENET_MEAN, IMAGENET_STD, PadToSquare, find_products_root, make_fake_products
from .models import load_checkpoint

# Fashion-MNIST class -> product articleTypes
MAPPING = {
    "T-shirt/top": ["Tshirts", "Tops"],
    "Trouser": ["Trousers", "Jeans", "Track Pants"],
    "Pullover": ["Sweaters", "Sweatshirts"],
    "Dress": ["Dresses"],
    "Coat": ["Jackets"],
    "Sandal": ["Sandals", "Sports Sandals"],
    "Shirt": ["Shirts"],
    "Sneaker": ["Sports Shoes", "Casual Shoes"],
    "Bag": ["Handbags", "Backpacks"],
    "Ankle boot": ["Boots"],
}
TYPE_TO_FM = {t: FMNIST_CLASSES.index(k) for k, v in MAPPING.items() for t in v}


def to_fmnist_style(img: Image.Image, invert=True, size=28):
    g = ImageOps.grayscale(img)
    g = ImageOps.pad(g, (max(g.size),) * 2, color=255)
    g = g.resize((size, size), Image.BILINEAR)
    return ImageOps.invert(g) if invert else g


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--fmnist-ckpt", required=True)
    p.add_argument("--products-ckpt", default=None)
    p.add_argument("--max-per-class", type=int, default=300)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fm, fm_meta = load_checkpoint(a.fmnist_ckpt, map_location=device); fm.to(device)
    out = Path(a.fmnist_ckpt).parent / "domain_gap"; out.mkdir(exist_ok=True)

    root = str(make_fake_products("data/_fake_products")) if a.smoke else None
    csv, img_dir = find_products_root(root)
    df = pd.read_csv(csv, on_bad_lines="skip")
    df["id"] = df["id"].astype(str)
    have = {q.stem for q in Path(img_dir).glob("*.jpg")}
    df = df[df["id"].isin(have) & df["articleType"].isin(TYPE_TO_FM)]
    if a.products_ckpt:
        # evaluate only on the products TEST split so the real-photo model is not scored on its training images
        from .data import load_products_table
        pmeta = torch.load(a.products_ckpt, map_location="cpu", weights_only=False)["meta"]
        tasks = [t for t, _ in pmeta["tasks"]]
        mc = {t: 10 for t in tasks} if a.smoke else None
        _, _, te, _ = load_products_table(csv, img_dir, tasks, mc, pmeta["args"].get("seed", 42))
        df = df[df["id"].isin(set(te["id"]))]
    df = df.sample(frac=1.0, random_state=0).groupby("articleType").head(a.max_per_class).reset_index(drop=True)
    y = torch.tensor([TYPE_TO_FM[t] for t in df["articleType"]])
    print(f"{len(df)} real product photos across {y.unique().numel()} Fashion-MNIST classes")

    mean, std = fm_meta["mean"], fm_meta["std"]
    in_ch, size = fm_meta["in_chans"], fm_meta["img_size"]

    def fm_tensor(img, invert):
        g = to_fmnist_style(img, invert, 28)
        if in_ch == 3:
            g = g.convert("RGB").resize((size, size))
        elif size != 28:
            g = g.resize((size, size))
        return transforms.Normalize(mean, std)(transforms.ToTensor()(g))

    imgs = [Image.open(Path(img_dir) / f"{i}.jpg").convert("RGB") for i in df["id"]]
    results = {}
    for invert in [False, True]:
        preds = []
        with torch.no_grad():
            for s in range(0, len(imgs), 256):
                x = torch.stack([fm_tensor(im, invert) for im in imgs[s:s + 256]]).to(device)
                preds.append(fm(x).argmax(1).cpu())
        pr = torch.cat(preds)
        key = "fmnist_model_inverted" if invert else "fmnist_model_raw"
        results[key] = (pr == y).float().mean().item()
        if invert:
            fm_pred = pr

    if a.products_ckpt:
        pm, pmeta = load_checkpoint(a.products_ckpt, map_location=device); pm.to(device)
        types = pmeta["tasks"][0][1]
        tf = transforms.Compose([PadToSquare(), transforms.Resize(pmeta["img_size"]), transforms.ToTensor(),
                                 transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        # restrict the product model to articleTypes that map to a Fashion-MNIST class
        cols = [i for i, t in enumerate(types) if t in TYPE_TO_FM]
        col_fm = torch.tensor([TYPE_TO_FM[types[i]] for i in cols])
        preds = []
        with torch.no_grad():
            for s in range(0, len(imgs), 128):
                x = torch.stack([tf(im) for im in imgs[s:s + 128]]).to(device)
                lg = pm(x).float().cpu()[:, cols]
                preds.append(col_fm[lg.argmax(1)])
        results["real_photo_model"] = (torch.cat(preds) == y).float().mean().item()
        results["note"] = "all numbers on real photos use the products test split only"

    bench = json.loads((Path(a.fmnist_ckpt).parent / "summary.json").read_text())["test_top1"] \
        if (Path(a.fmnist_ckpt).parent / "summary.json").exists() else None
    results["fmnist_test_accuracy"] = bench
    (out / "domain_gap.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    # bar chart
    labels, vals = [], []
    if bench is not None:
        labels.append("Fashion-MNIST model\non Fashion-MNIST test"); vals.append(bench)
    labels += ["Fashion-MNIST model\non real photos (raw)", "Fashion-MNIST model\non real photos (inverted)"]
    vals += [results["fmnist_model_raw"], results["fmnist_model_inverted"]]
    if "real_photo_model" in results:
        labels.append("Real-photo model\non real photos"); vals.append(results["real_photo_model"])
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(labels, [v * 100 for v in vals], color=["#4f81bd", "#c0504d", "#f79646", "#9bbb59"][:len(vals)])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1, f"{v*100:.1f}%", ha="center")
    ax.set_ylim(0, 105); ax.set_ylabel("accuracy (%)"); ax.set_title("Benchmark accuracy ≠ real-world accuracy")
    ax.tick_params(axis="x", labelsize=8); fig.tight_layout(); fig.savefig(out / "domain_gap.png", dpi=130); plt.close(fig)

    # examples
    rng = np.random.default_rng(0)
    pick = rng.choice(len(imgs), size=min(8, len(imgs)), replace=False)
    fig, axes = plt.subplots(2, len(pick), figsize=(2 * len(pick), 4.6))
    axes = np.atleast_2d(axes)
    for k, i in enumerate(pick):
        axes[0, k].imshow(imgs[i]); axes[0, k].set_title(df["articleType"].iloc[i], fontsize=8)
        axes[1, k].imshow(to_fmnist_style(imgs[i]), cmap="gray")
        axes[1, k].set_title(f"pred: {FMNIST_CLASSES[int(fm_pred[i])]}", fontsize=8,
                             color="green" if fm_pred[i] == y[i] else "red")
        axes[0, k].axis("off"); axes[1, k].axis("off")
    fig.suptitle("Real photo → Fashion-MNIST style → benchmark model prediction"); fig.tight_layout()
    fig.savefig(out / "domain_gap_examples.png", dpi=120); plt.close(fig)
    print(f"saved to {out}")
    return results


if __name__ == "__main__":
    main()

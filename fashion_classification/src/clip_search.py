"""Part C: search the catalogue by WORDS or by a SKETCH (one shared embedding space).

Stage 1  Contrastive fine-tuning of CLIP (ViT-B/32, LAION-2B pre-training) on
         ~31k (product photo, caption) pairs. Captions are the real product
         names ("Nike Men White Sports Shoes") or an attribute sentence
         ("a photo of a women's red dress for party"). Symmetric InfoNCE loss.
Stage 2  Sketch encoder: a copy of the fine-tuned image tower is trained so that
         an automatically generated line drawing of a product lands next to the
         embedding of its photo (photo tower frozen, InfoNCE). Training sketches
         are made from the photos themselves (Canny edges + silhouette outlines),
         so no hand-drawn data is needed.

Evaluation (products test split):
  * text -> image retrieval, Recall@1/5/10 (exact product), pretrained vs fine-tuned
  * zero-shot product-type classification with prompts, pretrained vs fine-tuned
  * zero-shot on RARE product types (<150 images) that the supervised CNN never saw
  * sketch -> photo retrieval, Recall@K and type precision@10: plain CLIP vs sketch encoder
Exports clip_index.pt (text tower + sketch tower + searchable catalogue with thumbnails).

    python -m src.clip_search --epochs 5 --sketch-epochs 3
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from .data import PRODUCT_TASKS, PadToSquare, find_products_root, load_products_table, make_fake_products

ARCH, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"


# ---------------------------------------------------------------------------
# captions and sketches
# ---------------------------------------------------------------------------
def attribute_caption(row) -> str:
    g = {"Men": "men's", "Women": "women's", "Boys": "boys'", "Girls": "girls'", "Unisex": "unisex"}.get(
        str(row.get("gender")), "")
    colour = str(row.get("baseColour", "")).lower() if str(row.get("baseColour")) != "nan" else ""
    usage = str(row.get("usage", "")).lower() if str(row.get("usage")) != "nan" else ""
    t = str(row["articleType"]).lower()
    s = f"a photo of {g} {colour} {t}".replace("  ", " ").strip()
    return s + (f" for {usage} wear" if usage else "")


def caption(row, rng: random.Random) -> str:
    name = str(row.get("productDisplayName", "nan"))
    if name == "nan" or rng.random() < 0.4:
        return attribute_caption(row)
    return name


def make_sketch(img: Image.Image, rng: random.Random | None = None, size=224) -> Image.Image:
    """Photo -> black-on-white line drawing. Mixes Canny edges (detail) and the
    silhouette outline (what people actually doodle)."""
    import cv2
    rng = rng or random.Random(0)
    img = PadToSquare()(img.convert("RGB")).resize((size, size))
    g = np.asarray(img.convert("L"))
    g = cv2.GaussianBlur(g, (3, 3), 0)
    lo = rng.randint(40, 90)
    edges = cv2.Canny(g, lo, lo * 2.5)
    mask = (g < 245).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = np.zeros_like(g)
    thick = rng.choice([2, 3, 4])
    cv2.drawContours(outline, contours, -1, 255, thick)
    mode = rng.random()
    if mode < 0.35:
        lines = outline
    elif mode < 0.6:
        lines = edges
    else:  # outline + sparse inner edges
        keep = (np.random.default_rng(rng.randint(0, 1 << 30)).random(edges.shape) < 0.5).astype(np.uint8)
        lines = np.maximum(outline, edges * keep)
    if rng.random() < 0.7:
        lines = cv2.dilate(lines, np.ones((2, 2), np.uint8))
    return Image.fromarray(255 - lines).convert("RGB")


# ---------------------------------------------------------------------------
class Pairs(Dataset):
    def __init__(self, df, img_dir, preprocess, mode="text", seed=0, train=True):
        self.df, self.dir, self.pp, self.mode, self.train = df.reset_index(drop=True), Path(img_dir), preprocess, mode, train
        self.seed = seed

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = PadToSquare()(Image.open(self.dir / f"{row['id']}.jpg").convert("RGB"))
        rng = random.Random(i if not self.train else random.random())
        if self.mode == "text":
            return self.pp(img), caption(row, rng)
        return self.pp(img), self.pp(make_sketch(img, rng))


def build_clip(pretrained: bool, device):
    import open_clip
    model, pp_train, pp_val = open_clip.create_model_and_transforms(
        ARCH, pretrained=PRETRAINED if pretrained else None)
    return model.to(device), pp_train, pp_val, open_clip.get_tokenizer(ARCH)


def cosine_sched(opt, total, warmup):
    base = [g["lr"] for g in opt.param_groups]

    def step(i):
        f = (i + 1) / warmup if i < warmup else 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
    return step


def clip_loss(a, b, scale):
    logits = scale * a @ b.T
    y = torch.arange(a.shape[0], device=a.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


@torch.no_grad()
def encode_images(visual_fn, ds, device, bs=128, workers=2):
    out = []
    for x, _ in DataLoader(ds, batch_size=bs, num_workers=workers):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(F.normalize(visual_fn(x.to(device)).float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def encode_texts(model, tok, texts, device, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(F.normalize(model.encode_text(tok(texts[i:i + bs]).to(device)).float(), dim=-1).cpu())
    return torch.cat(out)


def recall_at(sim, ks=(1, 5, 10)):
    """sim (N,N): query i's correct item is i."""
    ranks = (sim > sim.diag()[:, None]).sum(1)
    return {f"R@{k}": (ranks < k).float().mean().item() for k in ks}


def type_precision(sim, types, k=10):
    top = sim.topk(k, dim=1).indices
    t = np.asarray(types)
    return float((t[top.numpy()] == t[:, None]).mean())


class _SketchView(Dataset):
    """Deterministic sketches of a dataframe (for evaluation)."""

    def __init__(self, df, img_dir, pp):
        self.df, self.dir, self.pp = df.reset_index(drop=True), Path(img_dir), pp

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.dir / f"{self.df.iloc[i]['id']}.jpg").convert("RGB")
        return self.pp(make_sketch(img, random.Random(1000 + i))), 0


class _PhotoView(_SketchView):
    def __getitem__(self, i):
        img = PadToSquare()(Image.open(self.dir / f"{self.df.iloc[i]['id']}.jpg").convert("RGB"))
        return self.pp(img), 0


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--sketch-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--sketch-lr", type=float, default=3e-5)
    p.add_argument("--catalogue-size", type=int, default=8000)
    p.add_argument("--eval-size", type=int, default=3000, help="test items used for retrieval metrics")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="outputs/c01_clip_search")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        a.epochs, a.sketch_epochs, a.batch_size, a.workers = 1, 1, 8, 0
        a.catalogue_size, a.eval_size = 60, 40
    root = str(make_fake_products("data/_fake_products")) if a.smoke else None
    csv, img_dir = find_products_root(root)
    mc = {t: 10 for t in PRODUCT_TASKS} if a.smoke else None
    tr, va, te, vocabs = load_products_table(csv, img_dir, PRODUCT_TASKS, mc, a.seed)
    types = vocabs["articleType"]
    print(f"train {len(tr)} | val {len(va)} | test {len(te)} | {len(types)} product types | {device}")

    model, pp_train, pp_val, tok = build_clip(not a.smoke, device)
    base, _, _, _ = build_clip(not a.smoke, device)   # frozen pre-trained copy for comparison
    base.eval()
    max_steps = 3 if a.smoke else None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = {"clip": [], "sketch": []}

    # ---------------- stage 1: text <-> image ----------------------------------
    dl = DataLoader(Pairs(tr, img_dir, pp_train, "text"), batch_size=a.batch_size, shuffle=True,
                    num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    decay = [p_ for n, p_ in model.named_parameters() if p_.ndim >= 2 and "logit_scale" not in n]
    no_decay = [p_ for n, p_ in model.named_parameters() if p_.ndim < 2 or "logit_scale" in n]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.98), eps=1e-6)
    total = a.epochs * (max_steps or len(dl))
    sched = cosine_sched(opt, total, warmup=min(100, total // 10 + 1))
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        model.train(); run = 0.0; n = 0
        for i, (x, caps) in enumerate(dl):
            if max_steps and i >= max_steps:
                break
            sched(step); step += 1
            x, t = x.to(device), tok(list(caps)).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                fi = F.normalize(model.encode_image(x), dim=-1)
                ft = F.normalize(model.encode_text(t), dim=-1)
                loss = clip_loss(fi.float(), ft.float(), model.logit_scale.exp().clamp(max=100))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += loss.item(); n += 1
        history["clip"].append({"epoch": ep + 1, "loss": run / max(n, 1), "time_s": round(time.time() - t0)})
        print(f"[text]   epoch {ep+1}/{a.epochs} loss {run/max(n,1):.4f}")
    model.eval()

    # ---------------- stage 2: sketch encoder ----------------------------------
    sketch_visual = copy.deepcopy(model.visual).train()
    for p_ in model.parameters():
        p_.requires_grad = False
    sdl = DataLoader(Pairs(tr, img_dir, pp_val, "sketch"), batch_size=a.batch_size, shuffle=True,
                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    sopt = torch.optim.AdamW(sketch_visual.parameters(), lr=a.sketch_lr, weight_decay=0.05)
    total = a.sketch_epochs * (max_steps or len(sdl))
    ssched = cosine_sched(sopt, total, warmup=min(100, total // 10 + 1))
    step = 0
    for ep in range(a.sketch_epochs):
        run = 0.0; n = 0
        for i, (x, s) in enumerate(sdl):
            if max_steps and i >= max_steps:
                break
            ssched(step); step += 1
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                fp = F.normalize(model.encode_image(x.to(device)).float(), dim=-1)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                fs = F.normalize(sketch_visual(s.to(device)).float(), dim=-1)
                loss = clip_loss(fs, fp, 1 / 0.05)
            sopt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(sopt); scaler.update()
            run += loss.item(); n += 1
        history["sketch"].append({"epoch": ep + 1, "loss": run / max(n, 1)})
        print(f"[sketch] epoch {ep+1}/{a.sketch_epochs} loss {run/max(n,1):.4f}")
    sketch_visual.eval()
    (out / "history.json").write_text(json.dumps(history, indent=2))

    # ---------------- evaluation ------------------------------------------------
    ev = te.sample(min(a.eval_size, len(te)), random_state=0).reset_index(drop=True)
    photos = _PhotoView(ev, img_dir, pp_val)
    sketches = _SketchView(ev, img_dir, pp_val)
    w = a.workers
    I_ft = encode_images(model.encode_image, photos, device, workers=w)
    I_base = encode_images(base.encode_image, photos, device, workers=w)
    names = [str(x) if str(x) != "nan" else attribute_caption(r) for x, (_, r) in zip(ev["productDisplayName"], ev.iterrows())]
    T_ft, T_base = encode_texts(model, tok, names, device), encode_texts(base, tok, names, device)
    metrics = {"n_eval": len(ev),
               "text_to_image": {"pretrained_clip": recall_at(T_base @ I_base.T),
                                 "finetuned_clip": recall_at(T_ft @ I_ft.T)}}
    # zero-shot product type
    prompts = [f"a photo of {t.lower()}" for t in types]
    tt = ev["articleType"].tolist()
    yi = torch.tensor([types.index(t) for t in tt])
    zs = {}
    for tag, m, I in [("pretrained_clip", base, I_base), ("finetuned_clip", model, I_ft)]:
        P = encode_texts(m, tok, prompts, device)
        zs[tag] = ((I @ P.T).argmax(1) == yi).float().mean().item()
    metrics["zero_shot_type_accuracy"] = zs

    # rare types: never seen by the supervised model (fewer than 150 images)
    full = pd.read_csv(csv, on_bad_lines="skip"); full["id"] = full["id"].astype(str)
    have = {q.stem for q in Path(img_dir).glob("*.jpg")}
    full = full[full["id"].isin(have)].dropna(subset=["articleType"])
    vc = full["articleType"].value_counts()
    lo, hi = (3, 10_000) if a.smoke else (20, 150)
    rare_types = sorted(vc[(vc >= lo) & (vc < hi)].index.tolist())
    if a.smoke:
        rare_types = types[:4]
    rare = full[full["articleType"].isin(rare_types)].groupby("articleType").head(40).reset_index(drop=True)
    if len(rare_types) >= 2 and len(rare):
        rp = [f"a photo of {t.lower()}" for t in rare_types]
        ry = torch.tensor([rare_types.index(t) for t in rare["articleType"]])
        rv = _PhotoView(rare, img_dir, pp_val)
        rz = {}
        for tag, m in [("pretrained_clip", base), ("finetuned_clip", model)]:
            I = encode_images(m.encode_image, rv, device, workers=w)
            rz[tag] = ((I @ encode_texts(m, tok, rp, device).T).argmax(1) == ry).float().mean().item()
        metrics["zero_shot_rare_types"] = {"n_types": len(rare_types), "n_images": len(rare),
                                           "types": rare_types, **rz}

    S_base = encode_images(model.encode_image, sketches, device, workers=w)   # plain image tower on sketches
    S_enc = encode_images(sketch_visual, sketches, device, workers=w)
    metrics["sketch_to_photo"] = {
        "clip_image_tower": {**recall_at(S_base @ I_ft.T), "type_P@10": type_precision(S_base @ I_ft.T, tt)},
        "sketch_encoder": {**recall_at(S_enc @ I_ft.T), "type_P@10": type_precision(S_enc @ I_ft.T, tt)},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "zero_shot_rare_types"}, indent=2))

    # ---------------- figures ------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in [(axes[0], "text_to_image", "Text → image retrieval"),
                           (axes[2], "sketch_to_photo", "Sketch → photo retrieval")]:
        d = metrics[key]; ks = ["R@1", "R@5", "R@10"]; xs = np.arange(3); wbar = 0.38
        for j, (lab, v) in enumerate(d.items()):
            bars = ax.bar(xs + (j - 0.5) * wbar, [v[k] * 100 for k in ks], wbar, label=lab.replace("_", " "))
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}", ha="center", fontsize=8)
        ax.set_xticks(xs); ax.set_xticklabels(ks); ax.set_ylim(0, 105); ax.set_title(title); ax.legend(fontsize=8)
        ax.set_ylabel("%")
    zz = [("seen types", metrics["zero_shot_type_accuracy"])]
    if "zero_shot_rare_types" in metrics:
        zz.append(("unseen rare types", metrics["zero_shot_rare_types"]))
    xs = np.arange(len(zz))
    for j, tag in enumerate(["pretrained_clip", "finetuned_clip"]):
        bars = axes[1].bar(xs + (j - 0.5) * 0.38, [z[1][tag] * 100 for z in zz], 0.38, label=tag.replace("_", " "))
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}", ha="center", fontsize=8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels([z[0] for z in zz]); axes[1].set_ylim(0, 105)
    axes[1].set_title("Zero-shot product-type accuracy"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "clip_metrics.png", dpi=140); plt.close(fig)

    def grid(query_imgs, query_titles, sim, fname, title):
        rows = len(query_titles)
        fig, ax = plt.subplots(rows, 6, figsize=(11, 2.3 * rows)); ax = np.atleast_2d(ax)
        for r in range(rows):
            if query_imgs[r] is None:
                ax[r, 0].text(0.5, 0.5, "\n".join(query_titles[r][i:i + 18] for i in range(0, len(query_titles[r]), 18)),
                              ha="center", va="center", fontsize=9, color="crimson"); ax[r, 0].set_title("TEXT QUERY", fontsize=8)
            else:
                ax[r, 0].imshow(query_imgs[r]); ax[r, 0].set_title(query_titles[r], fontsize=8, color="crimson")
            for c, j in enumerate(sim[r].topk(5).indices.tolist(), start=1):
                ax[r, c].imshow(Image.open(Path(img_dir) / f"{ev.iloc[j]['id']}.jpg").convert("RGB"))
                ax[r, c].set_title(f"{ev.iloc[j]['articleType']}\n{ev.iloc[j]['baseColour']} · {sim[r, j]:.2f}", fontsize=7)
            for x_ in ax[r]:
                x_.axis("off")
        fig.suptitle(title); fig.tight_layout(); fig.savefig(out / fname, dpi=120); plt.close(fig)

    queries = ["red dress for women", "black leather formal shoes for men", "blue denim jeans",
               "white sports shoes", "gold watch", "pink handbag"]
    Tq = encode_texts(model, tok, queries, device)
    grid([None] * len(queries), queries, Tq @ I_ft.T, "text_search_examples.png", "Text search: query → top-5 products")
    pick = np.random.default_rng(3).choice(len(ev), size=min(5, len(ev)), replace=False)
    sk_imgs = [make_sketch(Image.open(Path(img_dir) / f"{ev.iloc[i]['id']}.jpg"), random.Random(1000 + int(i))) for i in pick]
    grid(sk_imgs, [f"SKETCH of\n{ev.iloc[i]['articleType']}" for i in pick], (S_enc @ I_ft.T)[torch.as_tensor(pick)],
         "sketch_search_examples.png", "Sketch search: generated line drawing → top-5 products")
    # gallery of training sketches
    fig, ax = plt.subplots(2, 6, figsize=(11, 4.2))
    for k, i in enumerate(np.random.default_rng(5).choice(len(ev), size=min(6, len(ev)), replace=False).tolist()):
        im = Image.open(Path(img_dir) / f"{ev.iloc[i]['id']}.jpg").convert("RGB")
        ax[0, k].imshow(im); ax[1, k].imshow(make_sketch(im, random.Random(int(i))))
        ax[0, k].axis("off"); ax[1, k].axis("off"); ax[0, k].set_title(ev.iloc[i]["articleType"], fontsize=8)
    fig.suptitle("Automatically generated training sketches (top: photo, bottom: sketch)")
    fig.tight_layout(); fig.savefig(out / "sketch_generation.png", dpi=130); plt.close(fig)

    # ---------------- export search index for the app ---------------------------
    allp = pd.concat([tr, va, te]).reset_index(drop=True)
    cat = allp.sample(min(a.catalogue_size, len(allp)), random_state=1).reset_index(drop=True)
    E = encode_images(model.encode_image, _PhotoView(cat, img_dir, pp_val), device, workers=w)
    thumbs = []
    for pid in cat["id"]:
        im = Image.open(Path(img_dir) / f"{pid}.jpg").convert("RGB"); im.thumbnail((180, 240))
        b = io.BytesIO(); im.save(b, format="JPEG", quality=85); thumbs.append(b.getvalue())
    sd = {k: v.half() for k, v in model.state_dict().items() if not k.startswith("visual.")}
    cols = [c for c in ["id", "productDisplayName", "articleType", "baseColour", "gender", "usage", "season"] if c in cat]
    torch.save({"arch": ARCH, "text_state": sd, "sketch_visual": {k: v.half() for k, v in sketch_visual.state_dict().items()},
                "emb": E.half(), "meta": cat[cols].astype(str).to_dict("records"), "thumbs": thumbs,
                "types": types}, out / "clip_index.pt")
    print(f"exported clip_index.pt ({len(cat)} catalogue items) -> {out}")
    return metrics


if __name__ == "__main__":
    main()

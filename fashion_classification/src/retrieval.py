"""Visual similarity search ("find similar products") with the learned embeddings.

The backbone maps every photo to an embedding vector. Two products look alike
if their L2-normalised embeddings have a high cosine similarity, so
"shop similar items" is just nearest-neighbour search.

    python -m src.retrieval --ckpt outputs/p03_convnext_tiny_multitask/best.pt

Outputs in <run>/retrieval/:
    retrieval_metrics.json   precision@k (same articleType / same colour / both), mAP@10
    retrieval_examples.png   query -> top-5 results
    tsne.png                 2-D t-SNE map of test embeddings
and <run>/gallery.pt: a compact search index (embeddings + metadata + thumbnails)
used by the app, so the app works on a laptop without the 44k-image dataset.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import IGNORE, get_data
from .models import load_checkpoint


@torch.no_grad()
def embed(model, ds, device, workers=2, bs=128):
    E = []
    for x, _ in DataLoader(ds, batch_size=bs, num_workers=workers):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            E.append(model.embed(x.to(device)).float().cpu())
    return F.normalize(torch.cat(E), dim=1)


def precision_at_k(sim, q_lab, g_lab, ks=(1, 5, 10)):
    """sim: (Q,G). labels -100 are ignored on the query side."""
    valid = q_lab != IGNORE
    top = sim[valid].topk(max(ks), dim=1).indices
    hit = (g_lab[top] == q_lab[valid, None]).float()
    res = {f"P@{k}": hit[:, :k].mean().item() for k in ks}
    # mean average precision over the top-10
    k = max(ks)
    cum = hit.cumsum(1) / torch.arange(1, k + 1)
    ap = (cum * hit).sum(1) / hit.sum(1).clamp(min=1)
    res[f"mAP@{k}"] = ap.mean().item()
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--gallery-size", type=int, default=6000, help="items exported for the app")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(a.ckpt, map_location=device)
    model.to(device)
    if meta["dataset"] != "products":
        raise SystemExit("retrieval is for the products model")
    run_dir = Path(a.ckpt).parent
    out = run_dir / "retrieval"; out.mkdir(exist_ok=True)
    tasks = [t for t, _ in meta["tasks"]]
    workers = 0 if a.smoke else a.workers
    # train split = gallery (the "catalogue"), test split = queries
    train_dl, _, test_dl, _, _ = get_data("products", img_size=meta["img_size"], augment="none", tasks=tasks,
                                          batch_size=64, workers=workers, seed=meta["args"].get("seed", 42),
                                          smoke=a.smoke)
    gal_ds, q_ds = train_dl.dataset, test_dl.dataset
    # use un-augmented transform for the gallery too
    gal_ds.tf = q_ds.tf
    print(f"embedding gallery ({len(gal_ds)}) and queries ({len(q_ds)}) ...")
    G = embed(model, gal_ds, device, workers)
    Q = embed(model, q_ds, device, workers)
    sim = Q @ G.T

    def raw(ds, col):
        return ds.df[col].astype(str).tolist()

    metrics = {}
    for col in ["articleType", "baseColour"]:
        vocab = {v: i for i, v in enumerate(sorted(set(raw(gal_ds, col)) | set(raw(q_ds, col))))}
        gl = torch.tensor([vocab[v] for v in raw(gal_ds, col)])
        ql = torch.tensor([vocab[v] if v != "nan" else IGNORE for v in raw(q_ds, col)])
        metrics[col] = precision_at_k(sim, ql, gl)
    both_g = [f"{x}|{y}" for x, y in zip(raw(gal_ds, "articleType"), raw(gal_ds, "baseColour"))]
    both_q = [f"{x}|{y}" for x, y in zip(raw(q_ds, "articleType"), raw(q_ds, "baseColour"))]
    vocab = {v: i for i, v in enumerate(sorted(set(both_g) | set(both_q)))}
    metrics["articleType+baseColour"] = precision_at_k(
        sim, torch.tensor([vocab[v] for v in both_q]), torch.tensor([vocab[v] for v in both_g]))
    (out / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # ---- example grid ---------------------------------------------------------
    rng = np.random.default_rng(1)
    qs = rng.choice(len(q_ds), size=min(6, len(q_ds)), replace=False)
    fig, axes = plt.subplots(len(qs), 6, figsize=(11, 2.3 * len(qs)))
    axes = np.atleast_2d(axes)
    for r, qi in enumerate(qs):
        axes[r, 0].imshow(Image.open(q_ds.path(int(qi))).convert("RGB"))
        axes[r, 0].set_title("QUERY\n" + q_ds.df.iloc[int(qi)]["articleType"], fontsize=8, color="crimson")
        for c, gi in enumerate(sim[int(qi)].topk(5).indices.tolist(), start=1):
            axes[r, c].imshow(Image.open(gal_ds.path(gi)).convert("RGB"))
            row = gal_ds.df.iloc[gi]
            axes[r, c].set_title(f"{row['articleType']}\n{row['baseColour']} · {sim[int(qi), gi]:.2f}", fontsize=7)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle("Visual search: query → 5 most similar catalogue items"); fig.tight_layout()
    fig.savefig(out / "retrieval_examples.png", dpi=120); plt.close(fig)

    # ---- t-SNE ----------------------------------------------------------------
    from sklearn.manifold import TSNE
    n = min(3000, len(q_ds))
    sub = rng.choice(len(q_ds), size=n, replace=False)
    Z = TSNE(n_components=2, init="pca", perplexity=min(30, n - 1), random_state=0).fit_transform(Q[sub].numpy())
    cats = q_ds.df["masterCategory"].astype(str).values[sub] if "masterCategory" in q_ds.df else np.array(["?"] * n)
    fig, ax = plt.subplots(figsize=(8, 7))
    for c in sorted(set(cats)):
        m = cats == c
        ax.scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.6, label=f"{c} ({m.sum()})")
    ax.legend(markerscale=4, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("t-SNE of learned embeddings (test set, coloured by master category)")
    fig.tight_layout(); fig.savefig(out / "tsne.png", dpi=130); plt.close(fig)

    # ---- export compact gallery for the app -----------------------------------
    k = min(a.gallery_size, len(gal_ds))
    pick = np.sort(rng.choice(len(gal_ds), size=k, replace=False))
    thumbs = []
    for i in pick:
        im = Image.open(gal_ds.path(int(i))).convert("RGB")
        im.thumbnail((120, 160))
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=85); thumbs.append(buf.getvalue())
    df = gal_ds.df.iloc[pick]
    cols = [c for c in ["id", "productDisplayName", "articleType", "baseColour", "gender", "usage"] if c in df]
    torch.save({"emb": G[pick].half(), "meta": df[cols].astype(str).to_dict("records"), "thumbs": thumbs},
               run_dir / "gallery.pt")
    print(f"exported {k}-item search index -> {run_dir / 'gallery.pt'}")
    return metrics


if __name__ == "__main__":
    main()

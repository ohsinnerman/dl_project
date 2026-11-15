"""Full evaluation of a trained checkpoint.

Produces in <run dir>/eval/:
    metrics.json              top-1/top-5, macro P/R/F1, ECE before/after calibration
    classification_report.csv per-class precision / recall / F1 / support
    confusion_matrix.png      102x102 normalised confusion matrix
    most_confused.csv         the species pairs the model mixes up most
    worst_classes.png         15 hardest classes
    misclassified.png         gallery of errors (true vs predicted)
    gradcam_samples.png       Grad-CAM heatmaps for random test images
    reliability.png           calibration diagram (before / after temperature scaling)
and writes <run dir>/calibration.json (temperature + open-set threshold) used by the app.

python -m src.evaluate --ckpt outputs/convnext_tiny_cosine_aug-strong/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import get_dataloaders
from .models import load_checkpoint


@torch.no_grad()
def collect(model, loader, device):
    """Return logits, max-cosine scores (or None), embeddings, labels."""
    model.eval()
    L, C, E, Y = [], [], [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            emb = model.embed(x)
        emb = emb.float()
        logits = model.head(emb)
        L.append(logits.cpu()); E.append(emb.cpu()); Y.append(y)
        if model.head_type == "cosine":
            C.append(model.head.cosine(emb).max(1).values.cpu())
    cos = torch.cat(C) if C else None
    return torch.cat(L), cos, torch.cat(E), torch.cat(Y)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar T minimising NLL on val."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15):
    conf, pred = probs.max(1)
    acc = (pred == labels).float()
    bins = torch.linspace(0, 1, n_bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = (acc[m].mean() - conf[m].mean()).abs().item()
            total += gap * m.float().mean().item()
            rows.append((float((lo + hi) / 2), acc[m].mean().item(), int(m.sum())))
        else:
            rows.append((float((lo + hi) / 2), 0.0, 0))
    return total, rows


def ood_score(logits, cos, temperature):
    """Higher = more 'in-distribution'. Max-cosine for cosine heads, else max softmax."""
    if cos is not None:
        return cos
    return F.softmax(logits / temperature, 1).max(1).values


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--tpr", type=float, default=0.95,
                   help="fraction of known-class val images that must be accepted by the open-set threshold")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    from sklearn.metrics import classification_report, precision_recall_fscore_support
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.ckpt, map_location=device)
    model.to(device)
    run_dir = Path(args.ckpt).parent
    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    names = meta["class_names"]
    n_cls = len(names)
    workers = 0 if args.smoke else args.workers

    _, val_dl, test_dl, _ = get_dataloaders(
        args.data_root, meta["img_size"], args.batch_size, "none", workers,
        exclude_classes=meta.get("excluded_classes"), smoke=args.smoke,
    )

    # ---- calibration on validation set ------------------------------------
    v_logits, v_cos, _, v_y = collect(model, val_dl, device)
    T = fit_temperature(v_logits, v_y)
    v_score = ood_score(v_logits, v_cos, T)
    threshold = float(torch.quantile(v_score, 1 - args.tpr))
    calib = {"temperature": T, "ood_score": "max_cosine" if v_cos is not None else "max_softmax",
             "ood_threshold": threshold, "tpr_target": args.tpr}
    (run_dir / "calibration.json").write_text(json.dumps(calib, indent=2))

    # ---- test set ----------------------------------------------------------
    logits, cos, _, y = collect(model, test_dl, device)
    probs_raw = F.softmax(logits, 1)
    probs = F.softmax(logits / T, 1)
    pred = probs.argmax(1)
    top5 = logits.topk(min(5, n_cls), 1).indices
    top1_acc = (pred == y).float().mean().item()
    top5_acc = (top5 == y[:, None]).any(1).float().mean().item()
    P, R, F1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    ece_before, rel_before = ece(probs_raw, y)
    ece_after, rel_after = ece(probs, y)
    metrics = {"test_top1": top1_acc, "test_top5": top5_acc, "macro_precision": P,
               "macro_recall": R, "macro_f1": F1, "ece_before": ece_before,
               "ece_after_temperature": ece_after, **calib, "n_test": len(y)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    labels_present = list(range(n_cls))
    rep = classification_report(y, pred, labels=labels_present, target_names=names,
                                output_dict=True, zero_division=0)
    import pandas as pd
    df = pd.DataFrame(rep).T
    df.to_csv(out / "classification_report.csv")

    # ---- confusion matrix --------------------------------------------------
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, pr in zip(y.tolist(), pred.tolist()):
        cm[t, pr] += 1
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cmn, cmap="viridis", vmin=0, vmax=1)
    ax.set_xlabel("predicted class"); ax.set_ylabel("true class")
    ax.set_title(f"Normalised confusion matrix (test top-1 = {top1_acc:.3f})")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=120); plt.close(fig)

    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = [(names[i], names[j], int(off[i, j])) for i, j in zip(*np.unravel_index(
        np.argsort(off, axis=None)[::-1][:20], off.shape)) if off[i, j] > 0]
    pd.DataFrame(pairs, columns=["true", "predicted", "count"]).to_csv(out / "most_confused.csv", index=False)

    per_class = np.diag(cmn)
    worst = np.argsort(per_class)[:15]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([names[i] for i in worst][::-1], per_class[worst][::-1], color="#c0504d")
    ax.set_xlabel("per-class accuracy"); ax.set_xlim(0, 1); ax.set_title("15 hardest classes")
    fig.tight_layout(); fig.savefig(out / "worst_classes.png", dpi=130); plt.close(fig)

    # ---- reliability diagram ----------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 5))
    for rows, lab in [(rel_before, f"before (ECE {ece_before:.3f})"), (rel_after, f"after T={T:.2f} (ECE {ece_after:.3f})")]:
        xs = [r[0] for r in rows if r[2] > 0]; ys = [r[1] for r in rows if r[2] > 0]
        ax.plot(xs, ys, marker="o", label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title("Reliability diagram"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=130); plt.close(fig)

    # ---- galleries (misclassified + Grad-CAM) ------------------------------
    from .gradcam import GradCAM, denormalize, overlay
    ds = test_dl.dataset
    wrong = (pred != y).nonzero().flatten().tolist()
    rng = np.random.default_rng(0)
    if wrong:
        pick = rng.choice(wrong, size=min(12, len(wrong)), replace=False)
        fig, axes = plt.subplots(3, 4, figsize=(13, 10))
        for ax, i in zip(axes.flat, pick):
            x, t = ds[int(i)]
            ax.imshow(denormalize(x)); ax.axis("off")
            ax.set_title(f"true: {names[t]}\npred: {names[int(pred[i])]} ({probs[i].max():.2f})", fontsize=9)
        for ax in axes.flat[len(pick):]:
            ax.axis("off")
        fig.suptitle("Misclassified test images"); fig.tight_layout()
        fig.savefig(out / "misclassified.png", dpi=110); plt.close(fig)

    cam = GradCAM(model)
    pick = rng.choice(len(ds), size=min(8, len(ds)), replace=False)
    fig, axes = plt.subplots(2, 8, figsize=(22, 6))
    for k, i in enumerate(pick):
        x, t = ds[int(i)]
        heat, c, _ = cam(x[None].to(device))
        img = denormalize(x)
        axes[0, k].imshow(img); axes[0, k].set_title(f"true: {names[t]}", fontsize=8)
        axes[1, k].imshow(overlay(img, heat)); axes[1, k].set_title(f"pred: {names[c]}", fontsize=8)
        axes[0, k].axis("off"); axes[1, k].axis("off")
    cam.remove()
    fig.suptitle("Grad-CAM: where the model looks"); fig.tight_layout()
    fig.savefig(out / "gradcam_samples.png", dpi=110); plt.close(fig)
    print(f"saved evaluation to {out}")
    return metrics


if __name__ == "__main__":
    main()

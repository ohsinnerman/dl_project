"""Full evaluation of a trained checkpoint -> <run>/eval/ and <run>/calibration.json

    python -m src.evaluate --ckpt outputs/<run>/best.pt

metrics.json              per-task accuracy + macro-F1, main-task top-5, ECE before/after calibration
classification_report.csv per-class precision/recall/F1 (main task)
confusion_matrix.png      main task
most_confused.csv         most frequently confused class pairs
worst_classes.png         hardest classes
misclassified.png         gallery of mistakes
gradcam_samples.png       Grad-CAM heatmaps
reliability.png           calibration before/after temperature scaling
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import IGNORE, get_data
from .models import load_checkpoint


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    outs = {t: [] for t in model.tasks}
    E, Y, COS = [], [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            emb = model.embed(x)
        emb = emb.float()
        for t, h in model.heads.items():
            outs[t].append(h.float()(emb).cpu())
        if model.head_type == "cosine":
            COS.append(model.head.cosine(emb).max(1).values.cpu())
        E.append(emb.cpu()); Y.append(y)
    return {t: torch.cat(v) for t, v in outs.items()}, torch.cat(Y), torch.cat(E), (torch.cat(COS) if COS else None)


def fit_temperature(logits, labels):
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(1)
    acc = (pred == labels).float()
    bins = torch.linspace(0, 1, n_bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += (acc[m].mean() - conf[m].mean()).abs().item() * m.float().mean().item()
            rows.append(((lo + hi).item() / 2, acc[m].mean().item()))
    return total, rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--tpr", type=float, default=0.95)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import classification_report, f1_score

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(a.ckpt, map_location=device)
    model.to(device)
    run_dir = Path(a.ckpt).parent
    out = run_dir / "eval"; out.mkdir(exist_ok=True)
    specs = meta["tasks"]; tasks = [t for t, _ in specs]
    main_t, names = specs[0]
    _, val_dl, test_dl, _, _ = get_data(
        meta["dataset"], root=a.data_root, img_size=meta["img_size"], augment="none",
        tasks=tasks if meta["dataset"] == "products" else None, in_chans=meta["in_chans"],
        batch_size=64, workers=0 if a.smoke else a.workers, seed=meta["args"].get("seed", 42), smoke=a.smoke)

    # ---- calibration + open-set threshold on validation (main task) ----------
    v_out, v_y, _, v_cos = collect(model, val_dl, device)
    vm = v_y[:, 0] != IGNORE
    T = fit_temperature(v_out[main_t][vm], v_y[vm, 0])
    v_score = v_cos[vm] if v_cos is not None else F.softmax(v_out[main_t][vm] / T, 1).max(1).values
    calib = {"temperature": T, "ood_score": "max_cosine" if v_cos is not None else "max_softmax",
             "ood_threshold": float(torch.quantile(v_score, 1 - a.tpr)), "tpr_target": a.tpr}
    (run_dir / "calibration.json").write_text(json.dumps(calib, indent=2))

    # ---- test metrics --------------------------------------------------------
    t_out, y, _, _ = collect(model, test_dl, device)
    metrics = {}
    for i, (t, cls) in enumerate(specs):
        m = y[:, i] != IGNORE
        pr = t_out[t][m].argmax(1)
        metrics[f"{t}_acc"] = (pr == y[m, i]).float().mean().item()
        metrics[f"{t}_macro_f1"] = f1_score(y[m, i], pr, average="macro", zero_division=0)
        metrics[f"{t}_n"] = int(m.sum())
    m0 = y[:, 0] != IGNORE
    logits, y0 = t_out[main_t][m0], y[m0, 0]
    probs_raw, probs = F.softmax(logits, 1), F.softmax(logits / T, 1)
    pred = probs.argmax(1)
    k = min(5, logits.shape[1])
    metrics["main_top5"] = (logits.topk(k, 1).indices == y0[:, None]).any(1).float().mean().item()
    e0, rel0 = ece(probs_raw, y0); e1, rel1 = ece(probs, y0)
    metrics.update(ece_before=e0, ece_after_temperature=e1, **calib)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    n = len(names)
    rep = classification_report(y0, pred, labels=list(range(n)), target_names=names, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out / "classification_report.csv")

    cm = np.zeros((n, n), dtype=np.int64)
    for t_, p_ in zip(y0.tolist(), pred.tolist()):
        cm[t_, p_] += 1
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = max(6, 0.28 * n + 3)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    fs = 9 if n <= 15 else 6
    ax.set_xticklabels(names, rotation=90, fontsize=fs); ax.set_yticklabels(names, fontsize=fs)
    if n <= 15:
        for i in range(n):
            for j in range(n):
                if cmn[i, j] >= 0.01:
                    ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix: {main_t} (test acc {metrics[main_t + '_acc']:.3f})")
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=130); plt.close(fig)

    off = cm.copy(); np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:20]
    pairs = [(names[i], names[j], int(off[i, j])) for i, j in zip(*np.unravel_index(order, off.shape)) if off[i, j] > 0]
    pd.DataFrame(pairs, columns=["true", "predicted", "count"]).to_csv(out / "most_confused.csv", index=False)

    per = np.diag(cmn); worst = np.argsort(per)[:min(15, n)]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(worst) + 1.5))
    ax.barh([names[i] for i in worst][::-1], per[worst][::-1], color="#c0504d")
    ax.set_xlim(0, 1); ax.set_xlabel("per-class accuracy"); ax.set_title("Hardest classes")
    fig.tight_layout(); fig.savefig(out / "worst_classes.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for rows, lab in [(rel0, f"before (ECE {e0:.3f})"), (rel1, f"after T={T:.2f} (ECE {e1:.3f})")]:
        ax.plot([r[0] for r in rows], [r[1] for r in rows], marker="o", label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=130); plt.close(fig)

    # ---- galleries -----------------------------------------------------------
    from .gradcam import GradCAM, denormalize, overlay
    ds = test_dl.dataset
    idx_all = m0.nonzero().flatten()
    wrong = idx_all[(pred != y0)].tolist()
    rng = np.random.default_rng(0)
    mean, std = meta["mean"], meta["std"]
    if wrong:
        pick = rng.choice(wrong, size=min(12, len(wrong)), replace=False)
        fig, axes = plt.subplots(3, 4, figsize=(12, 10))
        for ax, i in zip(axes.flat, pick):
            x, yy = ds[int(i)]
            j = int((idx_all == int(i)).nonzero()[0])
            ax.imshow(denormalize(x, mean, std)); ax.axis("off")
            ax.set_title(f"true: {names[int(yy[0])]}\npred: {names[int(pred[j])]} ({probs[j].max():.2f})", fontsize=8)
        for ax in axes.flat[len(pick):]:
            ax.axis("off")
        fig.suptitle("Misclassified test images"); fig.tight_layout()
        fig.savefig(out / "misclassified.png", dpi=110); plt.close(fig)

    cam = GradCAM(model)
    if cam.available:
        pick = rng.choice(len(ds), size=min(8, len(ds)), replace=False)
        fig, axes = plt.subplots(2, 8, figsize=(20, 5.5))
        for k_, i in enumerate(pick):
            x, yy = ds[int(i)]
            heat, c, _ = cam(x[None].to(device))
            img = denormalize(x, mean, std)
            axes[0, k_].imshow(img); axes[0, k_].set_title(f"true: {names[int(yy[0])]}", fontsize=8)
            axes[1, k_].imshow(overlay(img, heat)); axes[1, k_].set_title(f"pred: {names[c]}", fontsize=8)
            axes[0, k_].axis("off"); axes[1, k_].axis("off")
        fig.suptitle("Grad-CAM: where the model looks"); fig.tight_layout()
        fig.savefig(out / "gradcam_samples.png", dpi=110); plt.close(fig)
    cam.remove()
    print(f"saved evaluation to {out}")
    return metrics


if __name__ == "__main__":
    main()

"""Open-world experiment: the innovative part of the project.

A normal classifier assumes every photo belongs to one of its 102 classes.
In the real world, users photograph species the model has never seen (or
things that are not flowers at all). We test two abilities:

1. OPEN-SET REJECTION -- can the model say "I don't know this flower"?
   Train on 92 classes, hold out 10 entirely. At test time, images from the
   10 unseen species should get LOW confidence scores. We compare three scores:
       MSP          max softmax probability   (Hendrycks & Gimpel, 2017)
       Energy       logsumexp of logits       (Liu et al., NeurIPS 2020)
       Max-cosine   similarity to nearest class prototype (cosine head)
   Metrics: AUROC and FPR@95%TPR.

2. FEW-SHOT LEARNING OF NEW SPECIES WITHOUT RETRAINING -- weight imprinting
   (Qi et al., CVPR 2018). For each new species, average the embeddings of
   k example photos and append that vector as a new class in the cosine head.
   No gradient steps. We report accuracy for k = 1, 2, 5, 10, 20 shots over
   several random trials, on (a) the new classes alone and (b) all 102 classes
   together ("generalised" accuracy -- old classes must not be forgotten).

Usage:
    python -m src.train --model convnext_tiny --head cosine --holdout 10 --epochs 30
    python -m src.openworld --ckpt outputs/convnext_tiny_cosine_aug-strong_holdout10/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from .classes import CLASS_NAMES
from .data import build_transforms, get_labels, load_split
from .models import load_checkpoint


@torch.no_grad()
def embed_all(model, ds, device, bs=64, workers=2):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers)
    E, Y = [], []
    for x, y in dl:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            e = model.embed(x.to(device))
        E.append(e.float().cpu()); Y.append(y)
    return torch.cat(E), torch.cat(Y)


def auroc_fpr95(pos_scores: np.ndarray, neg_scores: np.ndarray):
    """pos = known (should score high), neg = unknown."""
    from sklearn.metrics import roc_auc_score, roc_curve
    y = np.r_[np.ones_like(pos_scores), np.zeros_like(neg_scores)]
    s = np.r_[pos_scores, neg_scores]
    auroc = roc_auc_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    fpr95 = float(fpr[np.searchsorted(tpr, 0.95)])
    return float(auroc), fpr95


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--shots", default="1,2,5,10,20")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.ckpt, map_location=device)
    model.to(device)
    excluded = meta.get("excluded_classes")
    if not excluded:
        raise SystemExit("checkpoint was not trained with --holdout; nothing to evaluate")
    if model.head_type != "cosine":
        print("warning: linear head -> imprinting uses normalised weights only; cosine head recommended")
    workers = 0 if args.smoke else args.workers
    out = Path(args.ckpt).parent / "openworld"
    out.mkdir(exist_ok=True)

    known = [c for c in range(len(CLASS_NAMES)) if c not in set(excluded)]
    _, eval_tf = build_transforms(meta["img_size"], "none")
    test = load_split("test", eval_tf, args.data_root, args.smoke)
    support_pool = ConcatDataset([load_split("train", eval_tf, args.data_root, args.smoke),
                                  load_split("val", eval_tf, args.data_root, args.smoke)])
    support_pool._labels = get_labels(support_pool.datasets[0]) + get_labels(support_pool.datasets[1])

    print("embedding test set ...")
    E_test, Y_test = embed_all(model, test, device, workers=workers)
    print("embedding support pool ...")
    E_sup, Y_sup = embed_all(model, support_pool, device, workers=workers)

    W = F.normalize(model.head.weight.detach().float().cpu(), dim=1)  # (K, D)
    scale = model.head.scale.item() if model.head_type == "cosine" else 1.0
    En = F.normalize(E_test, dim=1)
    cos_known = En @ W.T
    if model.head_type == "cosine":
        logits = scale * cos_known
    else:
        logits = model.head.to("cpu")(E_test).detach()

    is_unknown = torch.tensor([int(y) in set(excluded) for y in Y_test])

    # ---------------- 1. open-set rejection --------------------------------
    scores = {
        "MSP": F.softmax(logits, 1).max(1).values,
        "Energy": torch.logsumexp(logits, 1),
        "Max-cosine": cos_known.max(1).values,
    }
    ood = {}
    for k, s in scores.items():
        au, fpr = auroc_fpr95(s[~is_unknown].numpy(), s[is_unknown].numpy())
        ood[k] = {"AUROC": au, "FPR@95TPR": fpr}
        print(f"open-set  {k:10s}  AUROC {au:.4f}  FPR@95 {fpr:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    s = scores["Max-cosine"]
    ax.hist(s[~is_unknown].numpy(), bins=50, alpha=0.6, density=True, label="known species")
    ax.hist(s[is_unknown].numpy(), bins=50, alpha=0.6, density=True, label="unseen species")
    ax.set_xlabel("max cosine similarity to class prototypes"); ax.set_ylabel("density")
    ax.set_title(f"Open-set separation (AUROC {ood['Max-cosine']['AUROC']:.3f})"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "openset_hist.png", dpi=130); plt.close(fig)

    # ---------------- 2. few-shot imprinting --------------------------------
    # label space after imprinting: [known classes in model order] + [excluded in order]
    new_label = {c: len(known) + i for i, c in enumerate(excluded)}
    old_label = {c: i for i, c in enumerate(known)}
    y_all = torch.tensor([old_label.get(int(c), new_label.get(int(c))) for c in Y_test])
    sup_by_class = {c: (Y_sup == c).nonzero().flatten() for c in excluded}
    max_shots = min(len(v) for v in sup_by_class.values())
    shots = [k for k in map(int, args.shots.split(",")) if k <= max_shots]

    rng = np.random.default_rng(0)
    fewshot = {}
    for k in shots:
        accs_new, accs_gen_old, accs_gen_new = [], [], []
        for _ in range(args.trials):
            protos = []
            for c in excluded:
                idx = rng.choice(sup_by_class[c].numpy(), size=k, replace=False)
                protos.append(F.normalize(F.normalize(E_sup[idx], dim=1).mean(0), dim=0))
            P = torch.stack(protos)                       # (N, D)
            cos_new = En @ P.T
            # (a) N-way accuracy among new classes only
            m_new = is_unknown
            pred_new = cos_new[m_new].argmax(1) + len(known)
            accs_new.append((pred_new == y_all[m_new]).float().mean().item())
            # (b) generalised: all classes compete
            full = torch.cat([cos_known, cos_new], 1)
            pred = full.argmax(1)
            accs_gen_old.append((pred[~m_new] == y_all[~m_new]).float().mean().item())
            accs_gen_new.append((pred[m_new] == y_all[m_new]).float().mean().item())
        o, n = np.mean(accs_gen_old), np.mean(accs_gen_new)
        fewshot[k] = {
            "new_only_acc": float(np.mean(accs_new)), "new_only_std": float(np.std(accs_new)),
            "gen_known_acc": float(o), "gen_new_acc": float(n),
            "gen_harmonic_mean": float(2 * o * n / (o + n + 1e-12)),
        }
        print(f"{k:2d}-shot | new-only {fewshot[k]['new_only_acc']:.3f}±{fewshot[k]['new_only_std']:.3f} | "
              f"generalised known {o:.3f} new {n:.3f} H {fewshot[k]['gen_harmonic_mean']:.3f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ks = list(fewshot)
    ax.errorbar(ks, [fewshot[k]["new_only_acc"] for k in ks], yerr=[fewshot[k]["new_only_std"] for k in ks],
                marker="o", capsize=3, label=f"{len(excluded)}-way, new species only")
    ax.plot(ks, [fewshot[k]["gen_new_acc"] for k in ks], marker="s", label="new species, all 102 classes compete")
    ax.plot(ks, [fewshot[k]["gen_known_acc"] for k in ks], marker="^", label="old species, all 102 compete")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel("photos per new species (shots)"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02)
    ax.set_title("Learning new species without retraining"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fewshot_curve.png", dpi=130); plt.close(fig)

    result = {"held_out_classes": [CLASS_NAMES[c] for c in excluded], "open_set": ood,
              "few_shot": fewshot, "trials": args.trials}
    (out / "openworld_results.json").write_text(json.dumps(result, indent=2))
    print(f"saved to {out}")
    return result


if __name__ == "__main__":
    main()

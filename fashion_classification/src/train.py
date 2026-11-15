"""Train a fashion classifier (single- or multi-task).

Fashion-MNIST (benchmark):
    python -m src.train --dataset fmnist --model mlp
    python -m src.train --dataset fmnist --model cnn
    python -m src.train --dataset fmnist --model resnet18_small
    python -m src.train --dataset fmnist --model efficientnet_b0 --epochs 10      # pretrained, 96px

Fashion Product Images (real photos, multi-task):
    python -m src.train --dataset products --model efficientnet_b0 --tasks articleType   # single-task
    python -m src.train --dataset products --model efficientnet_b0                       # 5 tasks
    python -m src.train --dataset products --model convnext_tiny --head cosine           # final model

Pipeline check without downloads:
    python -m src.train --dataset fmnist --model cnn --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IGNORE, PRODUCT_TASKS, get_data
from .models import ALL_MODELS, SCRATCH_MODELS, build_model, count_params, load_checkpoint, save_checkpoint


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["fmnist", "products"], default="fmnist")
    p.add_argument("--model", choices=ALL_MODELS, default="cnn")
    p.add_argument("--head", choices=["linear", "cosine"], default="linear")
    p.add_argument("--tasks", default=None, help="products only, comma list; first = main task "
                   f"(default: {','.join(PRODUCT_TASKS)})")
    p.add_argument("--aux-weight", type=float, default=0.5, help="loss weight of non-main tasks")
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--backbone-lr-mult", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--augment", choices=["none", "basic", "strong"], default="strong")
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="outputs")
    p.add_argument("--name", default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    scratch = a.model in SCRATCH_MODELS
    a.in_chans = 1 if (a.dataset == "fmnist" and scratch) else 3
    if a.img_size is None:
        a.img_size = 28 if a.in_chans == 1 else (96 if a.dataset == "fmnist" else 224)
    if a.batch_size is None:
        a.batch_size = 128 if a.dataset == "fmnist" and scratch else (64 if a.dataset == "fmnist" else 48)
    if a.lr is None:
        a.lr = 1e-3
    a.pretrained = not a.no_pretrained and not scratch
    a.task_list = a.tasks.split(",") if (a.tasks and a.dataset == "products") else None
    if a.smoke:
        a.epochs, a.pretrained, a.workers = 2, False, 0
        if a.dataset == "products":
            a.img_size, a.batch_size = 64, 16
        elif a.in_chans == 3:
            a.img_size = 32
    return a


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def cosine_lr(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def multitask_loss(outs: dict, y: torch.Tensor, tasks, aux_w, smoothing):
    total = 0.0
    for i, t in enumerate(tasks):
        yt = y[:, i]
        if (yt != IGNORE).any():
            l = F.cross_entropy(outs[t].float(), yt, ignore_index=IGNORE, label_smoothing=smoothing)
            total = total + (1.0 if i == 0 else aux_w) * l
    return total


@torch.no_grad()
def evaluate_loader(model, loader, device):
    """Per-task top-1 accuracy (ignoring unlabeled items) + main-task top-5 and loss."""
    model.eval()
    tasks = model.tasks
    correct = {t: 0 for t in tasks}; count = {t: 0 for t in tasks}
    top5 = loss = n = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outs = model.forward_all(x)
        for i, t in enumerate(tasks):
            m = y[:, i] != IGNORE
            if m.any():
                correct[t] += (outs[t][m].argmax(1) == y[m, i]).sum().item()
                count[t] += m.sum().item()
        main, ym = outs[tasks[0]].float(), y[:, 0]
        m = ym != IGNORE
        loss += F.cross_entropy(main[m], ym[m], reduction="sum").item()
        k = min(5, main.shape[1])
        top5 += (main[m].topk(k, 1).indices == ym[m, None]).any(1).sum().item()
        n += m.sum().item()
    res = {f"acc_{t}": correct[t] / max(count[t], 1) for t in tasks}
    res.update(top1=res[f"acc_{tasks[0]}"], top5=top5 / max(n, 1), loss=loss / max(n, 1))
    return res


def main(argv=None):
    a = parse_args(argv)
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dl, val_dl, test_dl, specs, info = get_data(
        a.dataset, root=a.data_root, img_size=a.img_size, augment=a.augment, tasks=a.task_list,
        in_chans=a.in_chans, batch_size=a.batch_size, workers=a.workers, seed=a.seed, smoke=a.smoke)
    tasks = [t for t, _ in specs]
    run = a.name or "_".join(filter(None, [a.dataset, a.model, a.head,
                                           "mt" if len(tasks) > 1 else "st", f"aug-{a.augment}",
                                           "smoke" if a.smoke else None]))
    out_dir = Path(a.out) / run
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(a.model, {t: len(c) for t, c in specs}, a.head, a.pretrained,
                        a.freeze_backbone, a.in_chans, a.img_size).to(device)
    total, trainable = count_params(model)
    print(f"[{run}] {a.model} | {total/1e6:.2f}M params ({trainable/1e6:.2f}M trainable) | tasks "
          + ", ".join(f"{t}({len(c)})" for t, c in specs)
          + f" | train {len(train_dl.dataset)} val {len(val_dl.dataset)} test {len(test_dl.dataset)} | {device}")

    head_p = [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad]
    bb_p = [p for n, p in model.named_parameters() if n.startswith("backbone") and p.requires_grad]
    bb_lr = a.lr * (a.backbone_lr_mult if a.pretrained else 1.0)
    groups = [{"params": head_p, "lr": a.lr, "base_lr": a.lr}]
    if bb_p:
        groups.append({"params": bb_p, "lr": bb_lr, "base_lr": bb_lr})
    wd = a.weight_decay if a.pretrained else min(a.weight_decay, 5e-4)
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    total_steps, warm = a.epochs * len(train_dl), a.warmup_epochs * len(train_dl)

    meta = {"model": a.model, "head": a.head, "dataset": a.dataset, "tasks": specs, "img_size": a.img_size,
            "in_chans": a.in_chans, "mean": list(info["mean"]), "std": list(info["std"]),
            "images_dir": info.get("images_dir"), "args": {k: v for k, v in vars(a).items()}}
    ckpt = out_dir / "best.pt"
    history, best, best_ep, step, t0 = [], -1.0, 0, 0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        if a.freeze_backbone:
            model.backbone.eval()
        s_loss = s_corr = s_n = 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * cosine_lr(step, total_steps, warm)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outs = model.forward_all(x)
            loss = multitask_loss(outs, y, tasks, a.aux_weight, a.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); step += 1
            m = y[:, 0] != IGNORE
            s_loss += loss.item() * x.size(0)
            s_corr += (outs[tasks[0]][m].argmax(1) == y[m, 0]).sum().item(); s_n += m.sum().item()
        v = evaluate_loader(model, val_dl, device)
        rec = {"epoch": ep, "train_loss": s_loss / max(len(train_dl.dataset), 1), "train_acc": s_corr / max(s_n, 1),
               "val_loss": v["loss"], "val_acc": v["top1"], **{f"val_{k}": v[k] for k in v if k.startswith("acc_")},
               "time_s": round(time.time() - t0, 1)}
        history.append(rec)
        flag = ""
        if v["top1"] > best:
            best, best_ep = v["top1"], ep
            save_checkpoint(ckpt, model, {**meta, "best_epoch": ep, "val_acc": best})
            flag = "  *best*"
        aux = " ".join(f"{t}={v['acc_'+t]:.3f}" for t in tasks[1:])
        print(f"ep {ep:3d} | train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} | "
              f"val acc {v['top1']:.4f} top5 {v['top5']:.3f} {aux}{flag}")
        if ep - best_ep >= a.patience:
            print(f"early stopping (no val improvement for {a.patience} epochs)")
            break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, out_dir / "curves.png", run)
    model, _ = load_checkpoint(ckpt, map_location=device)
    model.to(device)
    te = evaluate_loader(model, test_dl, device)
    summary = {"run": run, "dataset": a.dataset, "model": a.model, "head": a.head, "tasks": ",".join(tasks),
               "augment": a.augment, "params_M": round(total / 1e6, 2), "best_epoch": best_ep, "val_acc": best,
               "test_top1": te["top1"], "test_top5": te["top5"],
               **{f"test_{k}": te[k] for k in te if k.startswith("acc_") and k != f"acc_{tasks[0]}"},
               "train_time_s": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"TEST main ({tasks[0]}) top1 {te['top1']:.4f} top5 {te['top5']:.4f}  ->  {out_dir}")
    return summary


def plot_history(history, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val (main task)")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("Main-task accuracy"); ax[1].legend()
    for x in ax:
        x.set_xlabel("epoch"); x.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()

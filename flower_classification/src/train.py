"""Train a flower classifier.

Examples
--------
# CNN from scratch (baseline)
python -m src.train --model scratch_cnn --epochs 80 --lr 1e-3

# Transfer learning: frozen ResNet-50, train only the classifier (linear probe)
python -m src.train --model resnet50 --freeze-backbone --epochs 30 --lr 1e-3

# Full fine-tuning
python -m src.train --model efficientnet_b0 --epochs 30
python -m src.train --model convnext_tiny  --epochs 30 --head cosine   # final model
python -m src.train --model vit_b16        --epochs 20

# Quick pipeline check on CPU with random images (no download)
python -m src.train --model scratch_cnn --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import get_dataloaders, holdout_classes
from .models import ALL_MODELS, build_model, count_params, save_checkpoint


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=ALL_MODELS, default="convnext_tiny")
    p.add_argument("--head", choices=["linear", "cosine"], default="linear")
    p.add_argument("--freeze-backbone", action="store_true", help="linear probe: train head only")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="head LR (default depends on model)")
    p.add_argument("--backbone-lr-mult", type=float, default=0.1,
                   help="backbone LR = lr * this (discriminative fine-tuning)")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--augment", choices=["none", "basic", "strong"], default="strong")
    p.add_argument("--mixup", type=float, default=0.0, help="MixUp/CutMix probability (0 = off)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patience", type=int, default=10, help="early-stopping patience (epochs)")
    p.add_argument("--holdout", type=int, default=0,
                   help="hold out N classes entirely (open-world experiment)")
    p.add_argument("--trainval", action="store_true", help="train on train+val (demo model only)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="outputs")
    p.add_argument("--name", default=None, help="run name (default: auto)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="random fake data, 2 epochs, CPU-friendly")
    return p.parse_args(argv)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_loader(model, loader, device, criterion=None):
    model.eval()
    correct1 = correct5 = n = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += nn.functional.cross_entropy(logits, y).item() * y.size(0)
        top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
        correct1 += (top5[:, 0] == y).sum().item()
        correct5 += (top5 == y[:, None]).any(1).sum().item()
        n += y.size(0)
    return {"loss": loss_sum / max(n, 1), "top1": correct1 / max(n, 1), "top5": correct5 / max(n, 1)}


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.epochs, args.no_pretrained, args.workers = 2, True, 0
        args.img_size, args.batch_size = 64, 16
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretrained = not args.no_pretrained and args.model != "scratch_cnn"
    if args.lr is None:
        args.lr = 1e-3  # head LR; a pretrained backbone gets lr * backbone_lr_mult
    run = args.name or "_".join(filter(None, [
        args.model, args.head, "probe" if args.freeze_backbone else None,
        f"aug-{args.augment}", f"mix{args.mixup}" if args.mixup else None,
        f"holdout{args.holdout}" if args.holdout else None,
        "trainval" if args.trainval else None, "smoke" if args.smoke else None,
    ]))
    out_dir = Path(args.out) / run
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded = holdout_classes(args.holdout, seed=args.seed) if args.holdout else None
    train_dl, val_dl, test_dl, class_names = get_dataloaders(
        args.data_root, args.img_size, args.batch_size, args.augment, args.workers,
        exclude_classes=excluded, trainval=args.trainval, smoke=args.smoke,
    )
    num_classes = len(class_names)

    model = build_model(args.model, num_classes, args.head, pretrained, args.freeze_backbone).to(device)
    total, trainable = count_params(model)
    print(f"[{run}] {args.model} | params {total/1e6:.2f}M (trainable {trainable/1e6:.2f}M) | "
          f"classes {num_classes} | train {len(train_dl.dataset)} | device {device}")

    # Discriminative LRs: pretrained backbone learns slower than the new head.
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad]
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone") and p.requires_grad]
    bb_lr = args.lr * (args.backbone_lr_mult if pretrained else 1.0)
    groups = [{"params": head_params, "lr": args.lr, "base_lr": args.lr}]
    if bb_params:
        groups.append({"params": bb_params, "lr": bb_lr, "base_lr": bb_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    mixup_fn = None
    if args.mixup > 0:
        from timm.data import Mixup
        mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=args.mixup,
                         label_smoothing=args.label_smoothing, num_classes=num_classes)
        from timm.loss import SoftTargetCrossEntropy
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    steps_per_epoch = len(train_dl)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    history, best_acc, best_epoch, step = [], -1.0, -1, 0
    ckpt_path = out_dir / "best.pt"
    meta = {"model": args.model, "head": args.head, "class_names": class_names,
            "img_size": args.img_size, "excluded_classes": excluded, "args": vars(args)}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_backbone:
            model.backbone.eval()  # keep BatchNorm statistics frozen
        run_loss = run_correct = run_n = 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y_hard = y
            if mixup_fn is not None and x.size(0) % 2 == 0:
                x, y = mixup_fn(x, y)
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * cosine_lr(step, total_steps, warmup_steps)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            run_loss += loss.item() * x.size(0)
            run_correct += (logits.argmax(1) == y_hard).sum().item()
            run_n += x.size(0)

        val = evaluate_loader(model, val_dl, device, criterion=True)
        rec = {"epoch": epoch, "train_loss": run_loss / run_n, "train_acc": run_correct / run_n,
               "val_loss": val["loss"], "val_acc": val["top1"], "val_top5": val["top5"],
               "lr": optimizer.param_groups[0]["lr"], "time_s": round(time.time() - t0, 1)}
        history.append(rec)
        flag = ""
        if val["top1"] > best_acc:
            best_acc, best_epoch = val["top1"], epoch
            save_checkpoint(ckpt_path, model, {**meta, "best_epoch": epoch, "val_acc": best_acc})
            flag = "  *best*"
        print(f"ep {epoch:3d} | train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} | "
              f"val loss {val['loss']:.3f} acc {val['top1']:.3f} top5 {val['top5']:.3f}{flag}")
        if epoch - best_epoch >= args.patience:
            print(f"early stopping (no improvement for {args.patience} epochs)")
            break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, out_dir / "curves.png", run)

    # Final test-set evaluation with the best checkpoint
    from .models import load_checkpoint
    model, _ = load_checkpoint(ckpt_path, map_location=device)
    model.to(device)
    test = evaluate_loader(model, test_dl, device)
    summary = {"run": run, "model": args.model, "head": args.head, "probe": args.freeze_backbone,
               "augment": args.augment, "mixup": args.mixup, "best_epoch": best_epoch,
               "val_acc": best_acc, "test_top1": test["top1"], "test_top5": test["top5"],
               "params_M": round(total / 1e6, 2), "train_time_s": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"TEST top1 {test['top1']:.4f} top5 {test['top5']:.4f}  ->  {out_dir}")
    return summary


def plot_history(history, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()

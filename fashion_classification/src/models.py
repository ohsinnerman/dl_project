"""Model zoo for fashion classification.

All models are   backbone -> embedding -> one head per task.
The first task is the "main" task (category / articleType); Grad-CAM, the
confusion matrix, calibration and the open-set threshold use it.

From scratch (Fashion-MNIST, 1x28x28 input):
    mlp            2 hidden layers, no convolutions (shows why CNNs matter)
    cnn            3 conv blocks + BN + GAP (~0.3M params)
    resnet18_small ResNet-18 with a 3x3 stem and no max-pool (for tiny images)
ImageNet-pretrained (timm):
    resnet50, efficientnet_b0, convnext_tiny
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

TIMM_MODELS = {
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
}
SCRATCH_MODELS = ["mlp", "cnn", "resnet18_small"]
ALL_MODELS = SCRATCH_MODELS + list(TIMM_MODELS)


class MLP(nn.Module):
    def __init__(self, in_chans=1, img_size=28, hidden=(512, 256), dropout=0.2):
        super().__init__()
        d, layers = in_chans * img_size * img_size, [nn.Flatten()]
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers)
        self.num_features = d

    def forward(self, x):
        return self.net(x)


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """28x28 -> [32]x2 -> pool 14 -> [64]x2 -> pool 7 -> [128]x2 -> GAP."""

    def __init__(self, in_chans=1, dropout=0.3):
        super().__init__()
        self.blocks = nn.Sequential(
            _block(in_chans, 32), nn.MaxPool2d(2), nn.Dropout(0.1),
            _block(32, 64), nn.MaxPool2d(2), nn.Dropout(0.1),
            _block(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.num_features = 128

    def forward(self, x):
        return self.drop(self.pool(self.blocks(x)).flatten(1))


def _resnet18_small(in_chans=1):
    m = timm.create_model("resnet18", pretrained=False, num_classes=0, in_chans=in_chans)
    m.conv1 = nn.Conv2d(in_chans, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


class CosineClassifier(nn.Module):
    """logits = s * cos(f, w_c). Max cosine similarity doubles as an
    'is this a known product type?' score."""

    def __init__(self, in_features, num_classes, scale=16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_features) / math.sqrt(in_features))
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def cosine(self, f):
        return F.linear(F.normalize(f, dim=1), F.normalize(self.weight, dim=1))

    def forward(self, f):
        return self.scale * self.cosine(f)


class MultiTaskNet(nn.Module):
    def __init__(self, backbone, num_features, task_sizes: dict, head="linear", dropout=0.0):
        super().__init__()
        self.backbone = backbone
        self.tasks = list(task_sizes)
        self.head_type = head
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        heads = {}
        for i, (t, n) in enumerate(task_sizes.items()):
            heads[t] = CosineClassifier(num_features, n) if (i == 0 and head == "cosine") else nn.Linear(num_features, n)
        self.heads = nn.ModuleDict(heads)

    @property
    def head(self):  # main-task head
        return self.heads[self.tasks[0]]

    def embed(self, x):
        return self.backbone(x)

    def forward_all(self, x):
        f = self.drop(self.embed(x))
        return {t: h(f) for t, h in self.heads.items()}

    def forward(self, x):  # main task logits (used by Grad-CAM etc.)
        return self.head(self.drop(self.embed(x)))


def build_model(name, task_sizes: dict, head="linear", pretrained=True, freeze_backbone=False,
                in_chans=3, img_size=224):
    if name == "mlp":
        bb = MLP(in_chans, img_size); nf = bb.num_features
    elif name == "cnn":
        bb = SmallCNN(in_chans); nf = bb.num_features
    elif name == "resnet18_small":
        bb = _resnet18_small(in_chans); nf = bb.num_features
    elif name in TIMM_MODELS:
        bb = timm.create_model(TIMM_MODELS[name], pretrained=pretrained, num_classes=0, in_chans=in_chans)
        nf = bb.num_features
    else:
        raise ValueError(f"unknown model {name!r}; choose from {ALL_MODELS}")
    model = MultiTaskNet(bb, nf, task_sizes, head, dropout=0.2 if name in TIMM_MODELS else 0.0)
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    return model


def gradcam_target(model: MultiTaskNet):
    bb = model.backbone
    if isinstance(bb, SmallCNN):
        return bb.blocks[-1][-1], None
    if isinstance(bb, MLP):
        return None, None  # no spatial maps
    name = type(bb).__name__
    if name == "ResNet":
        return bb.layer4[-1], None
    if name == "EfficientNet":
        return bb.bn2, None
    if name == "ConvNeXt":
        return bb.stages[-1], None
    raise ValueError(f"no Grad-CAM target for {name}")


def count_params(model):
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def save_checkpoint(path, model, meta):
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    meta = ckpt["meta"]
    sizes = {t: len(c) for t, c in meta["tasks"]}
    model = build_model(meta["model"], sizes, meta.get("head", "linear"), pretrained=False,
                        in_chans=meta.get("in_chans", 3), img_size=meta["img_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta

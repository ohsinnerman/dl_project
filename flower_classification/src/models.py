"""Model zoo: a CNN trained from scratch + pretrained backbones via timm.

Every model is   backbone -> pooled feature vector -> head
so that we can (a) swap heads, (b) extract embeddings for the open-world
features, and (c) point Grad-CAM at the last spatial layer.
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (timm id, description)
TIMM_MODELS = {
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "vit_b16": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
}
ALL_MODELS = ["scratch_cnn", *TIMM_MODELS]


# --------------------------------------------------------------------------
# Baseline: CNN from scratch
# --------------------------------------------------------------------------
def _conv_block(cin, cout, n_convs=2):
    layers = []
    for i in range(n_convs):
        layers += [
            nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        ]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ScratchCNN(nn.Module):
    """VGG-style CNN: 5 conv blocks (32->512 channels), global average pooling.
    ~4.7M parameters. Input 224x224 -> 7x7x512 feature map."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.blocks = nn.Sequential(
            _conv_block(3, 32, 1),
            _conv_block(32, 64, 2),
            _conv_block(64, 128, 2),
            _conv_block(128, 256, 2),
            _conv_block(256, 512, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.num_features = 512

    def forward(self, x):
        x = self.pool(self.blocks(x)).flatten(1)
        return self.dropout(x)


# --------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------
class CosineClassifier(nn.Module):
    """logits = s * cos(f, w_c).

    Normalised features + normalised class weights. Because each class is
    just a unit vector in embedding space, NEW classes can be added at test
    time by "imprinting" the mean embedding of a few examples
    (Qi et al., "Low-Shot Learning with Imprinted Weights", CVPR 2018).
    The max cosine similarity also doubles as an out-of-distribution score.
    """

    def __init__(self, in_features: int, num_classes: int, scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_features) / math.sqrt(in_features))
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def cosine(self, f):
        return F.linear(F.normalize(f, dim=1), F.normalize(self.weight, dim=1))

    def forward(self, f):
        return self.scale * self.cosine(f)

    @torch.no_grad()
    def imprint(self, embeddings: torch.Tensor) -> int:
        """Append a new class whose weight is the normalised mean embedding.
        Returns the new class index."""
        w = F.normalize(F.normalize(embeddings, dim=1).mean(0, keepdim=True), dim=1)
        w = w * self.weight.norm(dim=1).mean()  # match existing weight scale
        self.weight = nn.Parameter(torch.cat([self.weight.data, w.to(self.weight)], 0))
        return self.weight.shape[0] - 1


class FlowerNet(nn.Module):
    def __init__(self, backbone: nn.Module, num_features: int, num_classes: int,
                 head: str = "linear", dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.head_type = head
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if head == "cosine":
            self.head = CosineClassifier(num_features, num_classes)
        else:
            self.head = nn.Linear(num_features, num_classes)

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.drop(self.embed(x)))


def build_model(name: str, num_classes: int = 102, head: str = "linear",
                pretrained: bool = True, freeze_backbone: bool = False) -> FlowerNet:
    if name == "scratch_cnn":
        bb = ScratchCNN()
        model = FlowerNet(bb, bb.num_features, num_classes, head)
    elif name in TIMM_MODELS:
        bb = timm.create_model(TIMM_MODELS[name], pretrained=pretrained, num_classes=0)
        model = FlowerNet(bb, bb.num_features, num_classes, head, dropout=0.2)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {ALL_MODELS}")

    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
        model.backbone.eval()
    return model


def gradcam_target(model: FlowerNet):
    """Return (target_layer, reshape_fn) for Grad-CAM."""
    bb = model.backbone
    if isinstance(bb, ScratchCNN):
        return bb.blocks[-1][-2], None  # last ReLU before pooling
    name = type(bb).__name__
    if name == "ResNet":
        return bb.layer4[-1], None
    if name == "EfficientNet":
        return bb.bn2, None
    if name == "ConvNeXt":
        return bb.stages[-1], None
    if name == "VisionTransformer":
        n_prefix = getattr(bb, "num_prefix_tokens", 1)

        def reshape(t):  # (B, 1+HW, C) -> (B, C, H, W)
            t = t[:, n_prefix:, :]
            s = int(math.sqrt(t.shape[1]))
            return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)

        return bb.blocks[-1].norm1, reshape
    raise ValueError(f"no Grad-CAM target known for {name}")


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_checkpoint(path, model: FlowerNet, meta: dict):
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    meta = ckpt["meta"]
    n_cls = ckpt["state_dict"]["head.weight"].shape[0]
    model = build_model(meta["model"], n_cls, meta.get("head", "linear"), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta

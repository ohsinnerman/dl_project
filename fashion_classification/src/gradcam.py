"""Grad-CAM (Selvaraju et al., ICCV 2017), implemented with hooks.

heatmap = ReLU( sum_k alpha_k * A_k ),  alpha_k = mean_ij dY_c / dA_k[i,j]
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import gradcam_target


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.layer, self.reshape = gradcam_target(model)
        self._acts = self._grads = None
        self._h = self.layer.register_forward_hook(self._save) if self.layer is not None else None

    @property
    def available(self):
        return self.layer is not None

    def _save(self, _m, _i, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self):
        if self._h:
            self._h.remove()

    def __call__(self, x, class_idx=None):
        """x: (1,C,H,W). Returns (heatmap HxW in [0,1] or None, class_idx, main-task logits)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1))
            if not self.available:
                return None, class_idx, logits.detach()
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        a, g = self._acts, self._grads
        if self.reshape is not None:
            a, g = self.reshape(a), self.reshape(g)
        cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().cpu().numpy(), class_idx, logits.detach()


def denormalize(x: torch.Tensor, mean, std) -> np.ndarray:
    """(C,H,W) normalised tensor -> HxWx3 float image in [0,1]."""
    c = x.shape[0]
    m = torch.tensor(mean).view(-1, 1, 1)
    s = torch.tensor(std).view(-1, 1, 1)
    img = (x.detach().cpu() * s + m).clamp(0, 1)
    if c == 1:
        img = img.repeat(3, 1, 1)
    return img.permute(1, 2, 0).numpy()


def overlay(img: np.ndarray, cam: np.ndarray | None, alpha=0.45) -> np.ndarray:
    import matplotlib.cm as cm
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    if cam is None:
        return (img * 255).astype(np.uint8)
    if cam.shape != img.shape[:2]:
        cam = F.interpolate(torch.from_numpy(cam)[None, None], size=img.shape[:2],
                            mode="bilinear", align_corners=False)[0, 0].numpy()
    out = (1 - alpha) * img + alpha * cm.jet(cam)[..., :3]
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)

"""Grad-CAM (Selvaraju et al., ICCV 2017), implemented from scratch with hooks.

heatmap = ReLU( sum_k  alpha_k * A_k ),  alpha_k = mean_{i,j} dY_c / dA_k[i,j]
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import FlowerNet, gradcam_target


class GradCAM:
    def __init__(self, model: FlowerNet):
        self.model = model
        self.layer, self.reshape = gradcam_target(model)
        self._acts = self._grads = None
        self._h = self.layer.register_forward_hook(self._save_act)

    def _save_act(self, _m, _i, out):
        # tensor hook (more robust than module backward hooks with in-place ops)
        self._acts = out
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grads = grad

    def remove(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1,3,H,W) normalised tensor. Returns (heatmap HxW in [0,1], class_idx, logits)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)  # needed when the backbone is frozen
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1))
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        acts, grads = self._acts, self._grads
        if self.reshape is not None:
            acts, grads = self.reshape(acts), self.reshape(grads)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), class_idx, logits.detach()


def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """img_rgb: HxWx3 uint8 or float in [0,1]; cam: HxW in [0,1]. Returns uint8 HxWx3."""
    import matplotlib.cm as cm
    img = img_rgb.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    if cam.shape != img.shape[:2]:
        cam_t = torch.from_numpy(cam)[None, None]
        cam = F.interpolate(cam_t, size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = cm.jet(cam)[..., :3]
    out = (1 - alpha) * img + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def denormalize(x: torch.Tensor) -> np.ndarray:
    from .data import IMAGENET_MEAN, IMAGENET_STD
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (x.detach().cpu() * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()

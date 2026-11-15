"""StyleLens: AI fashion catalogue assistant (Gradio demo).

    python app/app.py --ckpt checkpoints/best.pt

Upload or snap a photo of a fashion product and get:
  * product type (top-5, calibrated confidence) + "not sure" when it isn't a known type
  * auto-generated tags from the same network: colour, gender, usage, season
  * Grad-CAM heatmap of what the model looked at
  * visually similar products from the catalogue (embedding nearest-neighbour search)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import product_transforms  # noqa: E402
from src.gradcam import GradCAM, overlay  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

PRETTY = {"articleType": "Product type", "baseColour": "Colour", "gender": "Gender",
          "usage": "Usage", "season": "Season"}


class StyleService:
    def __init__(self, ckpt):
        ckpt = Path(ckpt)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.meta = load_checkpoint(ckpt, map_location=self.device)
        self.model.to(self.device)
        if self.meta["dataset"] != "products":
            raise SystemExit("the app needs the real-photo (products) model, not the Fashion-MNIST one")
        self.specs = self.meta["tasks"]
        _, self.tf = product_transforms(self.meta["img_size"], "none")
        cp = ckpt.parent / "calibration.json"
        self.calib = json.loads(cp.read_text()) if cp.exists() else {"temperature": 1.0, "ood_threshold": None}
        gp = ckpt.parent / "gallery.pt"
        self.gallery = torch.load(gp, map_location="cpu", weights_only=False) if gp.exists() else None
        if self.gallery:
            self.gallery["emb"] = self.gallery["emb"].float()
        self.cam = GradCAM(self.model)

    def analyse(self, img, k_similar=8):
        if img is None:
            return "Upload a photo first.", {}, None, []
        img = img.convert("RGB")
        x = self.tf(img)[None].to(self.device)
        heat, cls, _ = self.cam(x)
        with torch.no_grad():
            emb = self.model.embed(x).float()
            outs = {t: h(emb)[0].cpu() for t, h in self.model.heads.items()}
        main_t, types = self.specs[0]
        T = self.calib.get("temperature", 1.0)
        p_main = F.softmax(outs[main_t] / T, 0)
        top = p_main.topk(min(5, len(types)))
        label = {types[i]: float(p) for p, i in zip(top.values, top.indices)}

        score = (self.model.head.cosine(emb).max().item() if self.model.head_type == "cosine"
                 else p_main.max().item())
        thr = self.calib.get("ood_threshold")
        rows = []
        for t, classes in self.specs[1:]:
            p = F.softmax(outs[t], 0)
            rows.append(f"| {PRETTY.get(t, t)} | **{classes[int(p.argmax())]}** | {p.max():.0%} |")
        tags = "| Attribute | Prediction | Confidence |\n|---|---|---|\n" + "\n".join(rows) if rows else ""
        best = types[int(p_main.argmax())]
        if thr is not None and score < thr:
            head = (f"### 🤔 Not sure\nThis doesn't look like any of the {len(types)} product types I know "
                    f"(score {score:.2f} < {thr:.2f}). Closest: **{best}**.\n\n")
        else:
            head = f"### 👕 {best}\nConfidence **{p_main.max():.1%}** (calibrated)\n\n"

        vis = overlay(np.asarray(img.resize((x.shape[-1], x.shape[-2]))), heat)
        similar = []
        if self.gallery is not None:
            sims = F.normalize(emb.cpu(), dim=1) @ self.gallery["emb"].T
            vals, idx = sims[0].topk(min(k_similar, sims.shape[1]))
            for v, i in zip(vals.tolist(), idx.tolist()):
                m = self.gallery["meta"][i]
                th = Image.open(io.BytesIO(self.gallery["thumbs"][i])).convert("RGB")
                cap = f"{m.get('productDisplayName', m.get('articleType'))} · {v:.2f}"
                similar.append((th, cap))
        return head + tags, label, vis, similar


def build_ui(svc: StyleService):
    import gradio as gr
    n_types = len(svc.specs[0][1])
    with gr.Blocks(title="StyleLens") as demo:
        gr.Markdown(
            "# 🛍️ StyleLens: AI fashion catalogue assistant\n"
            f"Recognises **{n_types} product types** and auto-tags "
            + ", ".join(PRETTY.get(t, t).lower() for t, _ in svc.specs[1:])
            + " with **one** multi-task network, then finds visually similar products"
            + (f" in a {len(svc.gallery['meta'])}-item catalogue." if svc.gallery else ".")
        )
        with gr.Tab("Analyse"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(type="pil", label="Product photo", sources=["upload", "webcam", "clipboard"])
                    btn = gr.Button("Analyse", variant="primary")
                    cam = gr.Image(label="Grad-CAM: what the model looked at")
                with gr.Column(scale=1):
                    summary = gr.Markdown()
                    lab = gr.Label(num_top_classes=5, label="Product type: top 5")
            gal = gr.Gallery(label="Visually similar products", columns=8, height=260)
            btn.click(svc.analyse, inp, [summary, lab, cam, gal])
            inp.upload(svc.analyse, inp, [summary, lab, cam, gal])
        with gr.Tab("How it works"):
            gr.Markdown(
                "1. **Backbone** (ImageNet-pretrained ConvNeXt-Tiny, fine-tuned on ~44k Myntra product photos) turns "
                "an image into a feature vector (embedding).\n"
                "2. **Multi-task heads**: five classifiers share that embedding: product type, colour, gender, "
                "usage, season. One forward pass gives all tags.\n"
                "3. **Open-set check**: the product-type head is a cosine classifier; if the best similarity is "
                "below a threshold calibrated on validation data, the app says *not sure*.\n"
                "4. **Visual search**: similar products = nearest neighbours of the embedding (cosine similarity).\n"
                "5. **Grad-CAM** shows the evidence; **temperature scaling** makes confidence percentages honest."
            )
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "best.pt"))
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    if not Path(a.ckpt).exists():
        raise SystemExit(f"checkpoint not found: {a.ckpt}\nTrain first (see README) and put best.pt, "
                         "calibration.json and gallery.pt in checkpoints/.")
    build_ui(StyleService(a.ckpt)).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()

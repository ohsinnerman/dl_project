"""FloraLens -- open-world flower recogniser (Gradio demo).

    python app/app.py --ckpt checkpoints/best.pt

Tabs
  Identify   upload/snap a photo -> top-5 species, calibrated confidence,
             Grad-CAM heatmap, and "unknown species" rejection.
  Teach      add a NEW species from a handful of photos, instantly, with no
             retraining (weight imprinting on the cosine classifier).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_transforms  # noqa: E402
from src.gradcam import GradCAM, overlay  # noqa: E402
from src.models import load_checkpoint  # noqa: E402


class FlowerService:
    def __init__(self, ckpt: str):
        self.ckpt = Path(ckpt)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.meta = load_checkpoint(self.ckpt, map_location=self.device)
        self.model.to(self.device)
        self.base_names = list(self.meta["class_names"])
        self.names = list(self.base_names)
        _, self.tf = build_transforms(self.meta["img_size"], "none")
        calib_path = self.ckpt.parent / "calibration.json"
        self.calib = json.loads(calib_path.read_text()) if calib_path.exists() else {
            "temperature": 1.0, "ood_threshold": None}
        self.cosine = self.model.head_type == "cosine"
        self.taught_path = self.ckpt.parent / "taught_species.pt"
        self.n_base = len(self.base_names)
        if self.cosine and self.taught_path.exists():
            saved = torch.load(self.taught_path, map_location="cpu")
            for name, w in zip(saved["names"], saved["weights"]):
                self._append(name, w[None])
        self.cam = GradCAM(self.model)

    # ---------------------------------------------------------------- utils
    def _tensor(self, img):
        return self.tf(img.convert("RGB"))[None].to(self.device)

    def _append(self, name, emb):
        self.model.head.imprint(emb.to(self.device))
        self.names.append(name)

    def _save_taught(self):
        W = self.model.head.weight.detach().cpu()[self.n_base:]
        torch.save({"names": self.names[self.n_base:], "weights": list(W)}, self.taught_path)

    # ------------------------------------------------------------- identify
    def identify(self, img):
        if img is None:
            return {}, None, "Upload a photo first."
        x = self._tensor(img)
        heat, cls, logits = self.cam(x)
        T = self.calib.get("temperature", 1.0)
        probs = F.softmax(logits[0].float() / T, 0).cpu()
        top = probs.topk(min(5, len(self.names)))
        label = {self.names[i]: float(p) for p, i in zip(top.values, top.indices)}

        with torch.no_grad():
            emb = self.model.embed(x).float()
            score = (self.model.head.cosine(emb).max().item() if self.cosine
                     else probs.max().item())
        thr = self.calib.get("ood_threshold")
        img_np = np.asarray(img.convert("RGB").resize((x.shape[-1], x.shape[-2])))
        cam_img = overlay(img_np, heat)

        best = self.names[cls]
        taught = cls >= self.n_base
        if thr is not None and score < thr:
            verdict = (f"### 🤔 Unknown flower\nThis doesn't closely match any of the "
                       f"{len(self.names)} species I know (similarity {score:.2f} < threshold {thr:.2f}). "
                       f"Closest guess: **{best}**.\n\nIf you know what it is, teach me in the **Teach** tab.")
        else:
            verdict = (f"### 🌸 {best.title()}\nConfidence **{probs.max():.1%}** "
                       f"(calibrated){' · learned from your examples' if taught else ''}.")
        return label, cam_img, verdict

    # ---------------------------------------------------------------- teach
    def teach(self, name, files):
        from PIL import Image, ImageOps
        if not self.cosine:
            return "This checkpoint uses a linear head; train with `--head cosine` to enable teaching.", self.taught_list()
        name = (name or "").strip().lower()
        if not name:
            return "Enter the species name.", self.taught_list()
        if not files or len(files) < 1:
            return "Upload at least 1 photo (3–10 works best).", self.taught_list()
        if name in self.names:
            return f"'{name}' is already known.", self.taught_list()
        embs = []
        with torch.no_grad():
            for f in files:
                path = f if isinstance(f, str) else getattr(f, "name", f)
                im = Image.open(path).convert("RGB")
                for view in (im, ImageOps.mirror(im)):  # flip = free extra view
                    embs.append(self.model.embed(self._tensor(view)).float())
        self._append(name, torch.cat(embs))
        self._save_taught()
        return f"✅ Learned **{name}** from {len(files)} photo(s). Try it in the Identify tab.", self.taught_list()

    def reset(self):
        if self.cosine and len(self.names) > self.n_base:
            self.model.head.weight = torch.nn.Parameter(self.model.head.weight.data[: self.n_base])
            self.names = self.names[: self.n_base]
        if self.taught_path.exists():
            self.taught_path.unlink()
        return "Forgot all taught species.", self.taught_list()

    def taught_list(self):
        extra = self.names[self.n_base:]
        return "\n".join(f"- {n}" for n in extra) if extra else "_none yet_"


def build_ui(svc: FlowerService):
    import gradio as gr

    examples_dir = ROOT / "app" / "examples"
    examples = sorted(str(p) for p in examples_dir.glob("*.jpg")) if examples_dir.exists() else []

    with gr.Blocks(title="FloraLens") as demo:
        gr.Markdown(
            "# 🌼 FloraLens: open-world flower recognition\n"
            f"Knows **{svc.n_base} species** (Oxford 102 Flowers) · model `{svc.meta['model']}` · "
            "says *“I don't know”* for unfamiliar flowers · learns new species from a few photos."
        )
        with gr.Tab("Identify"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(type="pil", label="Flower photo", sources=["upload", "webcam", "clipboard"])
                    btn = gr.Button("Identify", variant="primary")
                    if examples:
                        gr.Examples(examples, inputs=inp)
                with gr.Column():
                    verdict = gr.Markdown()
                    lab = gr.Label(num_top_classes=5, label="Top-5 predictions")
                    cam = gr.Image(label="Grad-CAM: what the model looked at")
            btn.click(svc.identify, inp, [lab, cam, verdict])
            inp.upload(svc.identify, inp, [lab, cam, verdict])

        with gr.Tab("Teach a new species"):
            gr.Markdown("Upload **3–10 photos** of a flower the model doesn't know and give it a name. "
                        "It is added instantly: no retraining, no GPU.")
            with gr.Row():
                with gr.Column():
                    name = gr.Textbox(label="Species name", placeholder="e.g. jasmine")
                    files = gr.File(file_count="multiple", file_types=["image"], label="Example photos")
                    with gr.Row():
                        teach_btn = gr.Button("Teach", variant="primary")
                        reset_btn = gr.Button("Forget all taught species")
                with gr.Column():
                    status = gr.Markdown()
                    gr.Markdown("**Species you've taught:**")
                    taught = gr.Markdown(svc.taught_list())
            teach_btn.click(svc.teach, [name, files], [status, taught])
            reset_btn.click(svc.reset, None, [status, taught])

        with gr.Tab("How it works"):
            gr.Markdown(
                "1. **Backbone**: an ImageNet-pretrained network fine-tuned on Oxford 102 Flowers turns a photo into a "
                "feature vector (embedding).\n"
                "2. **Cosine classifier**: each species is a unit vector (prototype); the score is the cosine "
                "similarity between the photo's embedding and each prototype.\n"
                "3. **Open-set rejection**: if the best similarity is below a threshold calibrated on validation data "
                "(95% of known flowers accepted), the app answers *unknown*.\n"
                "4. **Teaching = weight imprinting**: a new species' prototype is the average embedding of your example "
                "photos, appended to the classifier. No gradient descent.\n"
                "5. **Grad-CAM** highlights the image regions that drove the decision; **temperature scaling** makes "
                "the confidence percentages honest."
            )
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "best.pt"))
    p.add_argument("--share", action="store_true", help="public gradio.live link")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    if not Path(args.ckpt).exists():
        raise SystemExit(f"checkpoint not found: {args.ckpt}\n"
                         "Train a model first (see README) and copy best.pt + calibration.json into checkpoints/.")
    svc = FlowerService(args.ckpt)
    build_ui(svc).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

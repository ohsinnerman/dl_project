"""FloraLens API (FastAPI).

    python web/backend/main.py                  # http://127.0.0.1:8000  (serves the built frontend too)

Endpoints
    GET    /api/info              model, number of species, taught species, features
    GET    /api/species           the 102 species the model was trained on
    POST   /api/identify          photo -> species, calibrated confidence, Grad-CAM, unknown flag
    POST   /api/teach             name + 1..20 photos -> new species added instantly (weight imprinting)
    DELETE /api/taught/{name}     forget one taught species
    DELETE /api/taught            forget all taught species
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from src.data import build_transforms  # noqa: E402
from src.gradcam import GradCAM, overlay  # noqa: E402
from src.models import load_checkpoint  # noqa: E402


def _png(arr: np.ndarray) -> str:
    b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


class FloraLens:
    def __init__(self, ckpt_dir: Path):
        ckpt = ckpt_dir / "best.pt"
        if not ckpt.exists():
            raise SystemExit(f"checkpoint not found: {ckpt}\nTrain first (README) and put best.pt + calibration.json there.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.model, self.meta = load_checkpoint(ckpt, map_location=self.device)
        self.model.to(self.device)
        self.base_names = list(self.meta["class_names"])
        self.n_base = len(self.base_names)
        self.cosine = self.model.head_type == "cosine"
        self.base_weight = self.model.head.weight.detach().clone()
        _, self.tf = build_transforms(self.meta["img_size"], "none")
        cp = ckpt_dir / "calibration.json"
        self.calib = json.loads(cp.read_text()) if cp.exists() else {"temperature": 1.0, "ood_threshold": None}
        self.taught_path = ckpt_dir / "taught_species.pt"
        self.taught: dict[str, dict] = {}   # name -> {"weight": tensor, "n": photos}
        if self.cosine and self.taught_path.exists():
            saved = torch.load(self.taught_path, map_location="cpu", weights_only=False)
            for name, w, n in zip(saved["names"], saved["weights"], saved.get("counts", [0] * len(saved["names"]))):
                self.taught[name] = {"weight": w, "n": int(n)}
        self._rebuild_head()
        self.cam = GradCAM(self.model)

    # ------------------------------------------------------------------
    @property
    def names(self):
        return self.base_names + list(self.taught)

    def _rebuild_head(self):
        if not self.cosine:
            return
        ws = [self.base_weight] + [t["weight"].to(self.base_weight)[None] for t in self.taught.values()]
        self.model.head.weight = torch.nn.Parameter(torch.cat(ws, 0))

    def _save(self):
        torch.save({"names": list(self.taught), "weights": [t["weight"].cpu() for t in self.taught.values()],
                    "counts": [t["n"] for t in self.taught.values()]}, self.taught_path)

    def _x(self, img):
        return self.tf(img.convert("RGB"))[None].to(self.device)

    def info(self):
        return {"model": self.meta["model"], "head": self.model.head_type, "n_species": self.n_base,
                "taught": [{"name": k, "photos": v["n"]} for k, v in self.taught.items()],
                "can_teach": self.cosine, "threshold": self.calib.get("ood_threshold"), "device": str(self.device)}

    # ------------------------------------------------------------------
    def identify(self, img: Image.Image):
        img = ImageOps.exif_transpose(img).convert("RGB")
        x = self._x(img)
        with self.lock:
            heat, cls, logits = self.cam(x)
        probs = F.softmax(logits[0].float() / self.calib.get("temperature", 1.0), 0).cpu()
        top = probs.topk(min(5, len(self.names)))
        with torch.no_grad():
            emb = self.model.embed(x).float()
            score = self.model.head.cosine(emb).max().item() if self.cosine else probs.max().item()
        thr = self.calib.get("ood_threshold")
        size = x.shape[-1]
        w, h = img.size; s = min(w, h)
        base = np.asarray(img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size)))
        return {
            "label": self.names[cls], "p": round(probs.max().item(), 4), "taught": cls >= self.n_base,
            "top": [{"label": self.names[int(i)], "p": round(float(v), 4), "taught": int(i) >= self.n_base}
                    for v, i in zip(top.values, top.indices)],
            "unknown": bool(thr is not None and score < thr), "score": round(score, 4), "threshold": thr,
            "input": _png(base), "gradcam": _png(overlay(base, heat)),
        }

    def teach(self, name: str, images: List[Image.Image]):
        if not self.cosine:
            raise HTTPException(400, "This model has a linear head. Train with --head cosine to enable teaching.")
        name = " ".join(name.strip().lower().split())
        if not name:
            raise HTTPException(400, "Give the species a name.")
        if name in self.base_names:
            raise HTTPException(409, f"'{name}' is already one of the {self.n_base} known species.")
        if not images:
            raise HTTPException(400, "Add at least one photo. Three to ten works best.")
        embs = []
        with torch.no_grad():
            for im in images:
                im = ImageOps.exif_transpose(im).convert("RGB")
                for view in (im, ImageOps.mirror(im)):
                    embs.append(F.normalize(self.model.embed(self._x(view)).float(), dim=1))
        proto = F.normalize(torch.cat(embs).mean(0), dim=0) * self.base_weight.norm(dim=1).mean()
        self.taught[name] = {"weight": proto.cpu(), "n": len(images)}   # re-teaching a name replaces it
        self._rebuild_head(); self._save()
        return {"name": name, "photos": len(images), **self.info()}

    def forget(self, name: str | None):
        if name is None:
            self.taught.clear()
        elif name in self.taught:
            del self.taught[name]
        else:
            raise HTTPException(404, f"'{name}' isn't a taught species.")
        self._rebuild_head(); self._save()
        return self.info()


def create_app(ckpt_dir: Path) -> FastAPI:
    svc = FloraLens(ckpt_dir)
    app = FastAPI(title="FloraLens API", version="1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    async def read(file: UploadFile) -> Image.Image:
        try:
            return Image.open(io.BytesIO(await file.read()))
        except Exception:
            raise HTTPException(400, f"'{file.filename}' isn't an image. Use JPG or PNG.")

    @app.get("/api/info")
    def info():
        return svc.info()

    @app.get("/api/species")
    def species():
        return svc.base_names

    @app.post("/api/identify")
    async def identify(file: UploadFile = File(...)):
        return svc.identify(await read(file))

    @app.post("/api/teach")
    async def teach(name: str = Form(...), files: List[UploadFile] = File(...)):
        if len(files) > 20:
            raise HTTPException(400, "Use at most 20 photos.")
        return svc.teach(name, [await read(f) for f in files])

    @app.delete("/api/taught/{name}")
    def forget_one(name: str):
        return svc.forget(name)

    @app.delete("/api/taught")
    def forget_all():
        return svc.forget(None)

    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            f = dist / path
            return FileResponse(f if path and f.is_file() else dist / "index.html")
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    import uvicorn
    print(f"FloraLens: http://{a.host}:{a.port}")
    uvicorn.run(create_app(Path(a.ckpt_dir)), host=a.host, port=a.port)


if __name__ == "__main__":
    main()

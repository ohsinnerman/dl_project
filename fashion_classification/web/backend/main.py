"""StyleLens API (FastAPI).

    python web/backend/main.py                 # http://127.0.0.1:8000  (serves the built frontend too)
    python web/backend/main.py --port 8000 --ckpt-dir checkpoints

Endpoints
    GET  /api/info                 what is loaded, which features are available
    POST /api/analyze              photo -> product type, tags, Grad-CAM, similar products
    POST /api/search/text          {"query": "...", "k": 24} -> products
    POST /api/search/sketch        drawing (PNG) -> products
    GET  /api/thumb/{src}/{i}      catalogue thumbnail (src = gallery | clip)
    GET  /api/examples             a few catalogue items to try
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src.data import product_transforms  # noqa: E402
from src.gradcam import GradCAM, overlay  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

TASK_LABELS = {"articleType": "Product type", "baseColour": "Colour", "gender": "Gender",
               "usage": "Usage", "season": "Season"}


def _png_data_url(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class StyleLens:
    def __init__(self, ckpt_dir: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()  # Grad-CAM hooks are not thread-safe
        ckpt = ckpt_dir / "best.pt"
        self.model = self.meta = None
        if ckpt.exists():
            self.model, self.meta = load_checkpoint(ckpt, map_location=self.device)
            self.model.to(self.device)
            if self.meta["dataset"] != "products":
                raise SystemExit("checkpoints/best.pt must be the product-photo model (p03), not Fashion-MNIST")
            self.specs = self.meta["tasks"]
            _, self.tf = product_transforms(self.meta["img_size"], "none")
            self.cam = GradCAM(self.model)
        cp = ckpt_dir / "calibration.json"
        self.calib = json.loads(cp.read_text()) if cp.exists() else {"temperature": 1.0, "ood_threshold": None}
        gp = ckpt_dir / "gallery.pt"
        self.gallery = torch.load(gp, map_location="cpu", weights_only=False) if gp.exists() else None
        if self.gallery:
            self.gallery["emb"] = F.normalize(self.gallery["emb"].float(), dim=1)
        self.clip = None
        ip = ckpt_dir / "clip_index.pt"
        if ip.exists():
            self._load_clip(ip)

    # ------------------------------------------------------------------ CLIP
    def _load_clip(self, path):
        import open_clip
        idx = torch.load(path, map_location="cpu", weights_only=False)
        model = open_clip.create_model(idx["arch"], pretrained=None)
        model.load_state_dict({k: v.float() for k, v in idx["text_state"].items()}, strict=False)
        model.visual.load_state_dict({k: v.float() for k, v in idx["sketch_visual"].items()})
        model.eval().to(self.device)
        from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
        pp = open_clip.image_transform(model.visual.image_size, is_train=False,
                                       mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)
        self.clip = {"model": model, "tok": open_clip.get_tokenizer(idx["arch"]), "pp": pp,
                     "emb": F.normalize(idx["emb"].float(), dim=1), "meta": idx["meta"], "thumbs": idx["thumbs"]}

    # ------------------------------------------------------------- helpers
    def info(self):
        return {
            "model": self.meta["model"] if self.meta else None,
            "product_types": self.specs[0][1] if self.meta else [],
            "tags": [TASK_LABELS.get(t, t) for t, _ in self.specs[1:]] if self.meta else [],
            "catalogue_size": len(self.gallery["meta"]) if self.gallery else 0,
            "text_catalogue_size": len(self.clip["meta"]) if self.clip else 0,
            "features": {"photo": self.model is not None, "similar": self.gallery is not None,
                         "text": self.clip is not None, "sketch": self.clip is not None},
            "device": str(self.device),
        }

    @staticmethod
    def _item(meta, i, src, score):
        return {"index": int(i), "source": src, "score": round(float(score), 4),
                "name": meta.get("productDisplayName") or meta.get("articleType"),
                "type": meta.get("articleType"), "colour": meta.get("baseColour"),
                "gender": meta.get("gender"), "usage": meta.get("usage"),
                "thumb": f"/api/thumb/{src}/{int(i)}"}

    # ------------------------------------------------------------ analyse
    def analyze(self, img: Image.Image, k: int = 12):
        if self.model is None:
            raise HTTPException(503, "No classifier checkpoint found in checkpoints/best.pt")
        img = img.convert("RGB")
        x = self.tf(img)[None].to(self.device)
        with self.lock:
            heat, _, _ = self.cam(x)
        with torch.no_grad():
            emb = self.model.embed(x).float()
            outs = {t: h(emb)[0].float().cpu() for t, h in self.model.heads.items()}
        main_t, types = self.specs[0]
        p = F.softmax(outs[main_t] / self.calib.get("temperature", 1.0), 0)
        top = p.topk(min(5, len(types)))
        score = (self.model.head.cosine(emb).max().item() if self.model.head_type == "cosine" else p.max().item())
        thr = self.calib.get("ood_threshold")
        tags = []
        for t, classes in self.specs[1:]:
            q = F.softmax(outs[t], 0)
            tags.append({"task": TASK_LABELS.get(t, t), "label": classes[int(q.argmax())], "p": round(q.max().item(), 4)})
        size = x.shape[-1]
        from src.data import PadToSquare
        base = np.asarray(PadToSquare()(img).resize((size, size)))
        res = {
            "type": {"label": types[int(p.argmax())], "p": round(p.max().item(), 4),
                     "top": [{"label": types[int(i)], "p": round(float(v), 4)} for v, i in zip(top.values, top.indices)]},
            "tags": tags,
            "unsure": bool(thr is not None and score < thr),
            "score": round(score, 4), "threshold": thr,
            "input": _png_data_url(base),
            "gradcam": _png_data_url(overlay(base, heat)) if heat is not None else None,
            "similar": [],
        }
        if self.gallery is not None:
            sims = (F.normalize(emb.cpu(), dim=1) @ self.gallery["emb"].T)[0]
            v, idx = sims.topk(min(k, sims.numel()))
            res["similar"] = [self._item(self.gallery["meta"][i], i, "gallery", s) for s, i in zip(v.tolist(), idx.tolist())]
        return res

    # ------------------------------------------------------------- search
    def _search(self, q: torch.Tensor, k: int):
        sims = (F.normalize(q.float().cpu(), dim=-1) @ self.clip["emb"].T)[0]
        v, idx = sims.topk(min(k, sims.numel()))
        return [self._item(self.clip["meta"][i], i, "clip", s) for s, i in zip(v.tolist(), idx.tolist())]

    def search_text(self, query: str, k: int = 24):
        if self.clip is None:
            raise HTTPException(503, "Text search needs checkpoints/clip_index.pt (run Part C)")
        with torch.no_grad():
            q = self.clip["model"].encode_text(self.clip["tok"]([query]).to(self.device))
        return self._search(q, k)

    def search_sketch(self, img: Image.Image, k: int = 24):
        if self.clip is None:
            raise HTTPException(503, "Sketch search needs checkpoints/clip_index.pt (run Part C)")
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img).convert("RGB")
        img = _crop_to_ink(img)
        with torch.no_grad():
            q = self.clip["model"].visual(self.clip["pp"](img)[None].to(self.device))
        return self._search(q, k)

    def thumb(self, src: str, i: int) -> bytes:
        store = self.gallery if src == "gallery" else self.clip if src == "clip" else None
        if store is None or not (0 <= i < len(store["thumbs"])):
            raise HTTPException(404, "no such thumbnail")
        return store["thumbs"][i]


def _crop_to_ink(img: Image.Image, pad=0.12) -> Image.Image:
    """Centre the drawing on a square canvas like the training sketches."""
    g = np.asarray(img.convert("L"))
    ys, xs = np.where(g < 200)
    if len(xs) == 0:
        return img
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0 + 1, y1 - y0 + 1
    side = int(max(w, h) * (1 + 2 * pad))
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(img.crop((x0, y0, x1 + 1, y1 + 1)), ((side - w) // 2, (side - h) // 2))
    return canvas


class TextQuery(BaseModel):
    query: str
    k: int = 24


def create_app(ckpt_dir: Path) -> FastAPI:
    svc = StyleLens(ckpt_dir)
    app = FastAPI(title="StyleLens API", version="1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    async def read_image(file: UploadFile) -> Image.Image:
        try:
            return Image.open(io.BytesIO(await file.read()))
        except Exception:
            raise HTTPException(400, "That file isn't an image. Upload a JPG or PNG.")

    @app.get("/api/info")
    def info():
        return svc.info()

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...)):
        return svc.analyze(await read_image(file))

    @app.post("/api/search/text")
    def search_text(q: TextQuery):
        if not q.query.strip():
            raise HTTPException(400, "Type what you're looking for, e.g. 'red dress for women'.")
        return {"query": q.query, "results": svc.search_text(q.query.strip(), min(q.k, 60))}

    @app.post("/api/search/sketch")
    async def search_sketch(file: UploadFile = File(...)):
        return {"results": svc.search_sketch(await read_image(file))}

    @app.get("/api/thumb/{src}/{i}")
    def thumb(src: str, i: int):
        return Response(svc.thumb(src, i), media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/examples")
    def examples(n: int = 8):
        store, src = (svc.gallery, "gallery") if svc.gallery else (svc.clip, "clip") if svc.clip else (None, None)
        if store is None:
            return []
        rng = np.random.default_rng(7)
        seen, out = set(), []
        for i in rng.permutation(len(store["meta"])).tolist():
            t = store["meta"][i].get("articleType")
            if t in seen:
                continue
            seen.add(t); out.append(StyleLens._item(store["meta"][i], i, src, 1.0))
            if len(out) >= n:
                break
        return out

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
    print(f"StyleLens: http://{a.host}:{a.port}")
    uvicorn.run(create_app(Path(a.ckpt_dir)), host=a.host, port=a.port)


if __name__ == "__main__":
    main()

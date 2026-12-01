"""Build a small report pack: metrics, plots, app screenshots and latency (no model weights).

    pip install playwright && playwright install --with-deps chromium
    python make_report_pack.py            # -> report_pack_flower.zip

Uses real Oxford 102 test photos. The open-world demo uses the model trained WITHOUT
10 species: a photo of a hidden species is shown as "undetermined", the species is
taught from 5 training photos, and a different test photo is then recognised.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
P_FINAL, P_OW = 8771, 8772
SHOTS = ROOT / "screenshots"
OW = ROOT / "outputs" / "10_openworld_holdout10"


def start(ckpt_dir, port):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # CPU, like a laptop
    p = subprocess.Popen([sys.executable, "web/backend/main.py", "--port", str(port), "--ckpt-dir", str(ckpt_dir)],
                         cwd=ROOT, env=env)
    t0 = time.time()
    while time.time() - t0 < 240:
        if p.poll() is not None:
            raise SystemExit("server exited")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=5)
            return p
        except Exception:
            time.sleep(2)
    raise SystemExit("server did not start")


def call(port, path, files, data=None, method="POST"):
    b = "----pack"
    body = b""
    for k, v in (data or {}).items():
        body += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for field, path_ in files:
        body += (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{Path(path_).name}\"\r\n"
                 f"Content-Type: image/jpeg\r\n\r\n").encode() + Path(path_).read_bytes() + b"\r\n"
    body += f"--{b}--\r\n".encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method=method,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    t = time.perf_counter()
    out = json.loads(urllib.request.urlopen(req, timeout=120).read())
    return (time.perf_counter() - t) * 1000, out


def delete(port, path):
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="DELETE"))


def main():
    from torchvision import datasets
    from src.classes import CLASS_NAMES
    if not (ROOT / "checkpoints" / "best.pt").exists():
        raise SystemExit("checkpoints/best.pt missing: run run_all.py first")
    if "--smoke" in sys.argv:  # fake photos, only to test this script
        import numpy as np
        from PIL import Image
        d = ROOT / "data" / "_fake_flowers"; d.mkdir(parents=True, exist_ok=True)
        files = {}
        for c in range(102):
            for k in range(6):
                f = d / f"{c}_{k}.jpg"
                if not f.exists():
                    Image.fromarray((np.random.default_rng(c * 10 + k).random((240, 320, 3)) * 255).astype("uint8")).save(f)
                files.setdefault(c, []).append(str(f))
        by_cls = lambda ds, c: files[c][:3] if ds == "train" else files[c][3:]
        test, train = "test", "train"
    else:
        test = datasets.Flowers102("data", split="test", download=True)
        train = datasets.Flowers102("data", split="train", download=True)
        by_cls = lambda ds, c: [str(f) for f, l in zip(ds._image_files, ds._labels) if l == c]

    # calibration for the open-world model (threshold for "undetermined")
    if OW.joinpath("best.pt").exists() and not OW.joinpath("calibration.json").exists():
        subprocess.run([sys.executable, "-m", "src.evaluate", "--ckpt", str(OW / "best.pt"),
                        *(["--smoke"] if "--smoke" in sys.argv else [])], cwd=ROOT, check=True)

    SHOTS.mkdir(exist_ok=True)
    procs = [start(ROOT / "checkpoints", P_FINAL)]
    lat = {}
    try:
        # pick clear known examples: the most confident test photo of a few species
        demo = {}
        for name in ["sunflower", "passion flower", "water lily", "bird of paradise"]:
            c = CLASS_NAMES.index(name)
            best = None
            for f in by_cls(test, c)[:12]:
                ms, r = call(P_FINAL, "/api/identify", [("file", f)])
                lat.setdefault("identify_all", []).append(ms)
                if (r["label"] == name or "--smoke" in sys.argv) and (best is None or r["p"] > best[1]):
                    best = (f, r["p"])
            if best:
                demo[name] = best[0]
        ids = sorted(lat.pop("identify_all"))
        lat["identify"] = ids[len(ids) // 2]

        held, teach_files, unknown_photo, later_photo, held_name = [], [], None, None, None
        if OW.joinpath("calibration.json").exists():
            procs.append(start(OW, P_OW))
            delete(P_OW, "/api/taught")
            held = json.loads((OW / "openworld" / "openworld_results.json").read_text())["held_out_classes"]
            for name in held:  # first hidden species with a photo flagged as unknown
                c = CLASS_NAMES.index(name)
                photos = by_cls(test, c)[:15]
                flagged = [f for f in photos if call(P_OW, "/api/identify", [("file", f)])[1]["unknown"]]
                if "--smoke" in sys.argv and not flagged:
                    flagged = photos[:1]
                if flagged and len(photos) > 1:
                    held_name, unknown_photo = name, flagged[0]
                    later_photo = next(f for f in photos if f != unknown_photo)
                    teach_files = by_cls(train, c)[:5]
                    break
            if teach_files:
                ms, _ = call(P_OW, "/api/teach", [("files", f) for f in teach_files], {"name": "__latency__"})
                lat["teach_5_photos"] = ms
                delete(P_OW, "/api/taught")
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "latency.json").write_text(json.dumps(lat, indent=2))
        print("latency (ms, CPU):", lat)

        import asyncio
        from playwright.async_api import async_playwright

        async def shots():
            async with async_playwright() as p:
                b = await p.chromium.launch(executable_path=os.environ.get("CHROME_PATH") or None)
                pg = await b.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=1.5)

                async def tab(port, label):
                    await pg.goto(f"http://127.0.0.1:{port}/"); await pg.wait_for_timeout(1200)
                    await pg.locator("nav button", has_text=label).click(); await pg.wait_for_timeout(500)

                async def identify(port, f, out, cam=False):
                    await tab(port, "Identify")
                    await pg.locator("input[type=file]").set_input_files(f)
                    await pg.wait_for_timeout(3500)
                    if cam:
                        await pg.get_by_text("Show where the model looked").click(); await pg.wait_for_timeout(600)
                    await pg.screenshot(path=SHOTS / out, full_page=True)

                await tab(P_FINAL, "Identify"); await pg.screenshot(path=SHOTS / "01_home.png")
                for i, (name, f) in enumerate(list(demo.items())[:2]):
                    await identify(P_FINAL, f, f"02_identify_{i + 1}.png")
                if demo:
                    await identify(P_FINAL, list(demo.values())[0], "03_identify_gradcam.png", cam=True)
                await tab(P_FINAL, "Known species"); await pg.screenshot(path=SHOTS / "07_species.png", full_page=True)
                if teach_files:
                    await identify(P_OW, unknown_photo, "04_undetermined.png")
                    await tab(P_OW, "Teach a species")
                    await pg.get_by_placeholder("e.g. jasmine").fill(held_name)
                    await pg.locator("input[type=file]").set_input_files(teach_files)
                    await pg.wait_for_timeout(800)
                    await pg.screenshot(path=SHOTS / "05a_teach_form.png", full_page=True)
                    await pg.get_by_role("button", name="Teach this species").click(); await pg.wait_for_timeout(4000)
                    await pg.screenshot(path=SHOTS / "05b_taught.png", full_page=True)
                    await identify(P_OW, later_photo, "06_recognised_after_teaching.png")
                m = await b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
                await m.goto(f"http://127.0.0.1:{P_FINAL}/"); await m.wait_for_timeout(1200)
                if demo:
                    await m.locator("input[type=file]").set_input_files(list(demo.values())[-1])
                    await m.wait_for_timeout(3500)
                await m.screenshot(path=SHOTS / "08_mobile.png")
                await b.close()

        asyncio.run(shots())
        (SHOTS / "demo.json").write_text(json.dumps({"known": list(demo), "taught": held_name,
                                                     "teach_photos": len(teach_files)}, indent=2))
        if teach_files:
            delete(P_OW, "/api/taught")
    finally:
        for p in procs:
            p.terminate()

    out = ROOT / "report_pack_flower.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for base in ["outputs", "results", "screenshots"]:
            for f in (ROOT / base).rglob("*"):
                if f.is_file() and f.suffix in {".png", ".json", ".csv", ".md"}:
                    z.write(f, f.relative_to(ROOT))
        for f in ["checkpoints/calibration.json"]:
            if (ROOT / f).exists():
                z.write(ROOT / f, f)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

"""Build a small report pack: metrics, plots, app screenshots and latency (no model weights).

    pip install playwright && playwright install --with-deps chromium
    python make_report_pack.py            # -> report_pack_fashion.zip (~20 MB)

Starts the web app on the CPU (like a laptop), drives it with a headless browser,
saves screenshots to screenshots/ and zips everything the report needs.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
SHOTS = ROOT / "screenshots"


def wait_for_server(proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit("web server exited; see output above")
        try:
            return json.loads(urllib.request.urlopen(f"{URL}/api/info", timeout=5).read())
        except Exception:
            time.sleep(2)
    raise SystemExit("web server did not start")


def post(path, data, ctype):
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": ctype})
    t = time.perf_counter()
    body = urllib.request.urlopen(req, timeout=120).read()
    return (time.perf_counter() - t) * 1000, json.loads(body)


def multipart(field, filename, content, ctype):
    b = "----pack"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode() + content + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def latency(info):
    """Median request time on CPU for each feature."""
    from PIL import Image, ImageDraw
    thumb = urllib.request.urlopen(f"{URL}/api/thumb/gallery/0").read() if info["catalogue_size"] else None
    res = {}
    if thumb:
        body, ct = multipart("file", "a.jpg", thumb, "image/jpeg")
        ts = [post("/api/analyze", body, ct)[0] for _ in range(6)][1:]
        res["analyze"] = sorted(ts)[len(ts) // 2]
    if info["features"]["text"]:
        ts = [post("/api/search/text", json.dumps({"query": "white sports shoes"}).encode(), "application/json")[0]
              for _ in range(6)][1:]
        res["text"] = sorted(ts)[len(ts) // 2]
        im = Image.new("RGB", (480, 480), "white"); d = ImageDraw.Draw(im)
        d.line([(80, 300), (380, 300), (400, 360), (60, 360), (80, 300)], fill="black", width=6)
        b = io.BytesIO(); im.save(b, "PNG")
        body, ct = multipart("file", "s.png", b.getvalue(), "image/png")
        ts = [post("/api/search/sketch", body, ct)[0] for _ in range(6)][1:]
        res["sketch"] = sorted(ts)[len(ts) // 2]
    return res


async def draw(page, strokes):
    c = page.locator("canvas")
    box = await c.bounding_box()
    for pts in strokes:
        x, y = pts[0]
        await page.mouse.move(box["x"] + box["width"] * x, box["y"] + box["height"] * y)
        await page.mouse.down()
        for x, y in pts[1:]:
            await page.mouse.move(box["x"] + box["width"] * x, box["y"] + box["height"] * y, steps=6)
        await page.mouse.up()
    await page.wait_for_timeout(2500)


SHOE = [[(0.12, 0.62), (0.18, 0.42), (0.34, 0.40), (0.46, 0.52), (0.82, 0.60), (0.90, 0.70), (0.88, 0.76),
         (0.14, 0.76), (0.12, 0.62)]]
TSHIRT = [[(0.36, 0.18), (0.20, 0.24), (0.08, 0.40), (0.20, 0.48), (0.28, 0.40), (0.28, 0.86), (0.72, 0.86),
           (0.72, 0.40), (0.80, 0.48), (0.92, 0.40), (0.80, 0.24), (0.64, 0.18), (0.58, 0.24), (0.42, 0.24),
           (0.36, 0.18)]]


async def screenshots(info):
    from playwright.async_api import async_playwright
    SHOTS.mkdir(exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path=os.environ.get("CHROME_PATH") or None)
        page = await b.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=1.5)

        async def go(mode):
            await page.goto(f"{URL}/")
            await page.wait_for_timeout(1200)
            await page.locator("nav button", has_text=mode.capitalize()).click()
            await page.wait_for_timeout(600)

        await go("photo")
        await page.screenshot(path=SHOTS / "01_home.png")
        if info["features"]["similar"]:
            await page.locator("button[title]").nth(1).click()
            await page.wait_for_timeout(3500)
            await page.screenshot(path=SHOTS / "02_photo_analysis.png", full_page=True)
            await page.get_by_text("Show what the model looked at").click()
            await page.wait_for_timeout(800)
            await page.screenshot(path=SHOTS / "03_photo_gradcam.png")
        if info["features"]["text"]:
            for i, q in enumerate(["red dress for women", "black leather formal shoes for men"]):
                await go("words")
                await page.get_by_placeholder("Describe it").fill(q)
                await page.keyboard.press("Enter")
                await page.wait_for_timeout(3000)
                await page.screenshot(path=SHOTS / f"04_words_{i + 1}.png", full_page=True)
            for i, s in enumerate([SHOE, TSHIRT]):
                await go("sketch")
                await draw(page, s)
                await page.screenshot(path=SHOTS / f"05_sketch_{i + 1}.png", full_page=True)
        m = await b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        await m.goto(f"{URL}/#photo"); await m.wait_for_timeout(1500)
        if info["features"]["similar"]:
            await m.locator("button[title]").nth(1).click(); await m.wait_for_timeout(3500)
        await m.screenshot(path=SHOTS / "06_mobile.png")
        await b.close()


def main():
    if not (ROOT / "checkpoints" / "best.pt").exists():
        raise SystemExit("checkpoints/best.pt missing: run run_all.py first")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # measure on CPU, like a laptop
    proc = subprocess.Popen([sys.executable, "web/backend/main.py", "--port", str(PORT)], cwd=ROOT, env=env)
    try:
        info = wait_for_server(proc)
        lat = latency(info)
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "latency.json").write_text(json.dumps(lat, indent=2))
        print("latency (ms, CPU):", lat)
        import asyncio
        asyncio.run(screenshots(info))
    finally:
        proc.terminate()

    out = ROOT / "report_pack_fashion.zip"
    keep = {".png", ".json", ".csv", ".md"}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for base in ["outputs", "results", "screenshots"]:
            for f in (ROOT / base).rglob("*"):
                if f.is_file() and f.suffix in keep:
                    z.write(f, f.relative_to(ROOT))
        cal = ROOT / "checkpoints" / "calibration.json"
        if cal.exists():
            z.write(cal, "checkpoints/calibration.json")
        # model metadata the report needs (class names), without weights
        import torch
        meta = torch.load(ROOT / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)["meta"]
        z.writestr("checkpoints/meta.json", json.dumps({k: meta[k] for k in ("model", "tasks", "img_size")}, indent=1))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

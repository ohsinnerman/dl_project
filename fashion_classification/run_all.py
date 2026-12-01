"""Run the whole experiment suite (train -> evaluate -> retrieval -> domain gap -> text/sketch search -> compare).

    python run_all.py              # everything (~2 h on a free T4)
    python run_all.py --quick      # core runs only (~50 min)
    python run_all.py --smoke      # 1-2 minute CPU check with fake data
    python run_all.py --only-clip  # only Part C: text + sketch search (~25 min on a T4)

Finished runs (outputs/<run>/summary.json present) are skipped, so a
disconnected Kaggle/Colab session can simply be re-run.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

EXPERIMENTS = [
    # ---- Part A: Fashion-MNIST benchmark ---------------------------------------
    ("f01_mlp",              "--dataset fmnist --model mlp --epochs 30"),
    ("f02_cnn",              "--dataset fmnist --model cnn --epochs 40 --patience 12"),
    ("f03_cnn_noaug",        "--dataset fmnist --model cnn --epochs 40 --patience 12 --augment none"),
    ("f04_resnet18_small",   "--dataset fmnist --model resnet18_small --epochs 30"),
    ("f05_efficientnet_b0",  "--dataset fmnist --model efficientnet_b0 --epochs 12"),
    # ---- Part B: real product photos, multi-task --------------------------------
    ("p01_effnet_single",    "--dataset products --model efficientnet_b0 --tasks articleType --epochs 12"),
    ("p02_effnet_multitask", "--dataset products --model efficientnet_b0 --epochs 12"),
    ("p03_convnext_multitask", "--dataset products --model convnext_tiny --head cosine --epochs 12"),
]
QUICK = {"f02_cnn", "p03_convnext_multitask"}
FINAL = "p03_convnext_multitask"
BENCH = "f02_cnn"


def sh(args):
    print("\n$ python", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="outputs")
    p.add_argument("--only-clip", action="store_true", help="run only Part C (text + sketch search)")
    a = p.parse_args()

    todo, final, bench = EXPERIMENTS, FINAL, BENCH
    if a.quick:
        todo = [e for e in EXPERIMENTS if e[0] in QUICK]
    if a.smoke:
        todo = [("s_f_cnn", "--dataset fmnist --model cnn"),
                ("s_f_mlp", "--dataset fmnist --model mlp"),
                ("s_f_effnet", "--dataset fmnist --model efficientnet_b0"),
                ("s_p_single", "--dataset products --model efficientnet_b0 --tasks articleType"),
                ("s_p_multi", "--dataset products --model convnext_tiny --head cosine")]
        final, bench = "s_p_multi", "s_f_cnn"
    common = ["--workers", str(a.workers), "--out", a.out]
    ev = ["--smoke"] if a.smoke else ["--workers", str(a.workers)]
    if a.smoke:
        common.append("--smoke")

    if a.only_clip:
        todo = []
    for name, targs in todo:
        d = Path(a.out) / name
        if not (d / "summary.json").exists():
            sh(["-m", "src.train", *targs.split(), "--name", name, *common])
        else:
            print(f"skip training {name} (done)")
        if not (d / "eval" / "metrics.json").exists():
            sh(["-m", "src.evaluate", "--ckpt", str(d / "best.pt"), *ev])

    fd, bd = Path(a.out) / final, Path(a.out) / bench
    if (fd / "best.pt").exists() and not (fd / "gallery.pt").exists():
        sh(["-m", "src.retrieval", "--ckpt", str(fd / "best.pt"), *ev])
    if (bd / "best.pt").exists() and not (bd / "domain_gap" / "domain_gap.json").exists():
        extra = ["--products-ckpt", str(fd / "best.pt")] if (fd / "best.pt").exists() else []
        sh(["-m", "src.domain_gap", "--fmnist-ckpt", str(bd / "best.pt"), *extra,
            *(["--smoke"] if a.smoke else [])])
    # Part C: text + sketch search (CLIP)
    cd = Path(a.out) / ("s_clip" if a.smoke else "c01_clip_search")
    if not (cd / "clip_index.pt").exists():
        sh(["-m", "src.clip_search", "--out", str(cd), "--workers", str(a.workers), *(["--smoke"] if a.smoke else [])])
    sh(["-m", "src.compare", "--runs", a.out, "--out", "results"])

    if (fd / "best.pt").exists():
        Path("checkpoints").mkdir(exist_ok=True)
        for f in ["best.pt", "calibration.json", "gallery.pt"]:
            if (fd / f).exists():
                shutil.copy(fd / f, Path("checkpoints") / f)
        if (cd / "clip_index.pt").exists():
            shutil.copy(cd / "clip_index.pt", Path("checkpoints") / "clip_index.pt")
        print("\napp model copied to checkpoints/  ->  python app/app.py")


if __name__ == "__main__":
    main()

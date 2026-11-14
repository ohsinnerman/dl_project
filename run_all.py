"""Run the whole experiment suite in order (train -> evaluate -> open-world -> compare).

    python run_all.py                # everything (~1.5-2 h on a free T4 GPU)
    python run_all.py --quick        # 3 core runs + open-world (~40 min)
    python run_all.py --only final   # just the model used by the app
    python run_all.py --smoke        # 1-minute CPU check with fake data

Runs whose outputs/<run>/summary.json already exists are skipped, so you can
re-launch after a Colab/Kaggle disconnect and it continues where it stopped.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# (run name, train args, group)
EXPERIMENTS = [
    # --- model comparison -------------------------------------------------
    ("01_scratch_cnn",          "--model scratch_cnn --epochs 80 --lr 1e-3 --patience 25 --weight-decay 1e-4", "full"),
    ("02_resnet50_probe",       "--model resnet50 --freeze-backbone --epochs 30", "quick"),
    ("03_efficientnet_b0",      "--model efficientnet_b0 --epochs 30", "full"),
    ("04_convnext_tiny_linear", "--model convnext_tiny --epochs 30", "full"),
    ("05_convnext_tiny_cosine", "--model convnext_tiny --head cosine --epochs 30", "final"),
    ("06_vit_b16",              "--model vit_b16 --epochs 20 --batch-size 32", "full"),
    # --- augmentation ablation (EfficientNet-B0; 03 = 'strong') ------------
    ("07_effnet_aug_none",      "--model efficientnet_b0 --epochs 30 --augment none", "full"),
    ("08_effnet_aug_basic",     "--model efficientnet_b0 --epochs 30 --augment basic", "full"),
    ("09_effnet_aug_mixup",     "--model efficientnet_b0 --epochs 30 --mixup 0.8", "full"),
    # --- open-world: hold out 10 species ----------------------------------
    ("10_openworld_holdout10",  "--model convnext_tiny --head cosine --holdout 10 --epochs 30", "quick"),
]
QUICK = {"02_resnet50_probe", "05_convnext_tiny_cosine", "10_openworld_holdout10"}


def sh(args):
    print("\n$ python", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", choices=["final"], default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()

    extra = ["--workers", str(a.workers), "--out", a.out]
    todo = EXPERIMENTS
    if a.only == "final":
        todo = [e for e in EXPERIMENTS if e[0] == "05_convnext_tiny_cosine"]
    elif a.quick:
        todo = [e for e in EXPERIMENTS if e[0] in QUICK]
    if a.smoke:
        todo = [("s1_scratch", "--model scratch_cnn", ""),
                ("s2_cosine", "--model scratch_cnn --head cosine", ""),
                ("s3_holdout", "--model scratch_cnn --head cosine --holdout 10", "")]
        extra += ["--smoke"]

    for name, targs, _ in todo:
        run_dir = Path(a.out) / name
        if (run_dir / "summary.json").exists():
            print(f"skip {name} (done)")
        else:
            sh(["-m", "src.train", *targs.split(), "--name", name, *extra])
        ev = ["--smoke"] if a.smoke else ["--workers", str(a.workers)]
        if "--holdout" in targs:
            if not (run_dir / "openworld" / "openworld_results.json").exists():
                sh(["-m", "src.openworld", "--ckpt", str(run_dir / "best.pt"), *ev])
        elif not (run_dir / "eval" / "metrics.json").exists():
            sh(["-m", "src.evaluate", "--ckpt", str(run_dir / "best.pt"), *ev])

    sh(["-m", "src.compare", "--runs", a.out, "--out", "results"])

    # copy the app model into checkpoints/
    final = Path(a.out) / ("s2_cosine" if a.smoke else "05_convnext_tiny_cosine")
    if (final / "best.pt").exists():
        Path("checkpoints").mkdir(exist_ok=True)
        for f in ["best.pt", "calibration.json"]:
            if (final / f).exists():
                shutil.copy(final / f, Path("checkpoints") / f)
        print("\napp model copied to checkpoints/  ->  python app/app.py")


if __name__ == "__main__":
    main()

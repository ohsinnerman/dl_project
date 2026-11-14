"""Collect every outputs/*/summary.json into one comparison table + chart.

python -m src.compare            -> results/comparison.md, results/comparison.csv, results/comparison.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="outputs")
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for s in sorted(Path(args.runs).glob("*/summary.json")):
        d = json.loads(s.read_text())
        m = s.parent / "eval" / "metrics.json"
        if m.exists():
            d["macro_f1"] = json.loads(m.read_text())["macro_f1"]
        rows.append(d)
    if not rows:
        raise SystemExit(f"no summary.json files under {args.runs}/")
    df = pd.DataFrame(rows)
    cols = ["run", "model", "head", "probe", "augment", "mixup", "params_M",
            "best_epoch", "val_acc", "test_top1", "test_top5", "macro_f1", "train_time_s"]
    df = df[[c for c in cols if c in df.columns]].sort_values("test_top1")
    out = Path(args.out); out.mkdir(exist_ok=True)
    df.to_csv(out / "comparison.csv", index=False)
    fmt = df.copy()
    for c in ["val_acc", "test_top1", "test_top5", "macro_f1"]:
        if c in fmt:
            fmt[c] = (fmt[c] * 100).map(lambda v: f"{v:.2f}%" if v == v else "")
    (out / "comparison.md").write_text(fmt.to_markdown(index=False))
    print(fmt.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 0.45 * len(df) + 1.5))
    ax.barh(df["run"], df["test_top1"] * 100, color="#4f81bd")
    for i, v in enumerate(df["test_top1"] * 100):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("test top-1 accuracy (%)"); ax.set_xlim(0, 105)
    ax.set_title("Oxford 102 Flowers: model comparison")
    fig.tight_layout(); fig.savefig(out / "comparison.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()

"""Collect outputs/*/summary.json into comparison tables (one per dataset) + charts.

python -m src.compare   ->  results/comparison_<dataset>.md/.csv/.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="outputs")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = []
    for s in sorted(Path(a.runs).glob("*/summary.json")):
        d = json.loads(s.read_text())
        m = s.parent / "eval" / "metrics.json"
        if m.exists():
            mm = json.loads(m.read_text())
            main_t = d["tasks"].split(",")[0]
            d["macro_f1"] = mm.get(f"{main_t}_macro_f1")
        rows.append(d)
    if not rows:
        raise SystemExit(f"no summary.json under {a.runs}/")
    out = Path(a.out); out.mkdir(exist_ok=True)
    df_all = pd.DataFrame(rows)
    for ds, df in df_all.groupby("dataset"):
        df = df.dropna(axis=1, how="all").sort_values("test_top1")
        df.to_csv(out / f"comparison_{ds}.csv", index=False)
        fmt = df.copy()
        for c in fmt.columns:
            if c in ("val_acc", "test_top1", "test_top5", "macro_f1") or c.startswith("test_acc_"):
                fmt[c] = (fmt[c] * 100).map(lambda v: f"{v:.2f}%" if v == v else "")
        (out / f"comparison_{ds}.md").write_text(fmt.to_markdown(index=False))
        print(f"\n== {ds} ==\n" + fmt.to_string(index=False))
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(df) + 1.5))
        ax.barh(df["run"], df["test_top1"] * 100, color="#4f81bd")
        for i, v in enumerate(df["test_top1"] * 100):
            ax.text(v + 0.5, i, f"{v:.2f}%", va="center", fontsize=9)
        ax.set_xlim(0, 105); ax.set_xlabel("test accuracy, main task (%)")
        ax.set_title({"fmnist": "Fashion-MNIST: model comparison",
                      "products": "Fashion Product Images (articleType): model comparison"}.get(ds, ds))
        fig.tight_layout(); fig.savefig(out / f"comparison_{ds}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()

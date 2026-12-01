# 🌼 FloraLens: Open-World Flower Image Classification

Deep learning project (Roll No. 4, **Flower Image Classification**). It classifies 102 flower species from the **Oxford 102 Flowers** dataset and adds an open-world layer on top of a standard classifier:

* it **says "I don't know"** when shown a flower species it was never trained on, and
* it **learns a new species from 3–10 photos instantly**, without retraining.

## What's inside

| Part | Details |
|---|---|
| Dataset | Oxford 102 Flowers: 8,189 images, 102 species, official splits (1,020 train / 1,020 val / 6,149 test) |
| Baseline | VGG-style CNN trained **from scratch** (5 conv blocks, BatchNorm, GAP, dropout) |
| Transfer learning | ResNet-50 (frozen, linear probe) · EfficientNet-B0 · ConvNeXt-Tiny · ViT-B/16 (fine-tuned) |
| Training | AdamW, warm-up + cosine LR, discriminative LRs (backbone 10× lower), label smoothing, mixed precision, early stopping |
| Augmentation ablation | none vs basic vs strong vs strong+MixUp/CutMix (hue jitter deliberately excluded because colour identifies species) |
| Evaluation | top-1/top-5, macro P/R/F1, 102×102 confusion matrix, most-confused pairs, hardest classes, error gallery |
| Explainability | **Grad-CAM** written from scratch (works for CNNs and ViT) |
| Calibration | temperature scaling, ECE, and reliability diagrams |
| **Innovation** | open-set rejection + few-shot species learning by **weight imprinting** on a cosine classifier |
| Demo | React + FastAPI web app (Identify, Teach a species, Known species). A Gradio app is also included |

## Project structure

```
flower_classification/
├── src/
│   ├── classes.py      102 species names
│   ├── data.py         dataset, splits, augmentation, held-out-class split
│   ├── models.py       scratch CNN, timm backbones, linear / cosine heads, imprinting
│   ├── train.py        training loop
│   ├── evaluate.py     metrics, plots, Grad-CAM gallery, calibration + open-set threshold
│   ├── gradcam.py      Grad-CAM implementation
│   ├── openworld.py    open-set + few-shot experiment (the innovation)
│   └── compare.py      builds the model-comparison table
├── web/                React frontend + FastAPI backend (main demo)
├── app/app.py          FloraLens Gradio demo
├── notebooks/flower_classification.ipynb   one-click Kaggle/Colab training
├── run_all.py          runs every experiment in order (resumable)
├── checkpoints/        put best.pt + calibration.json here for the app
└── results/            comparison table + chart
```

---

## How to run

### 1. Train on a free GPU (recommended)
1. The repo is on GitHub: `ohsinnerman/dl_project` (this project lives in `flower_classification/`).
2. Open `notebooks/flower_classification.ipynb` in **Kaggle** (GPU T4 + Internet ON) or **Google Colab** (T4 GPU).
3. Run all cells. `MODE="--quick"` takes about 40 minutes; `MODE=""` runs the full suite in about 1.5–2 hours.
4. Download `floralens_results.zip` at the end and unzip it inside your local `dl_project/flower_classification` folder.

### 2. Run the app on your laptop (CPU is fine)
```bash
cd flower_classification
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app/app.py                  # opens http://127.0.0.1:7860
python app/app.py --share          # optional public link for the viva
```

### 3. Training locally (if you have an NVIDIA GPU)
```bash
cd flower_classification
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python run_all.py --quick          # or: python run_all.py
python run_all.py --smoke          # 1-minute pipeline check on CPU, no download
```

Individual commands:
```bash
python -m src.train --model convnext_tiny --head cosine --epochs 30
python -m src.evaluate --ckpt outputs/<run>/best.pt
python -m src.train --model convnext_tiny --head cosine --holdout 10 --epochs 30
python -m src.openworld --ckpt outputs/<holdout run>/best.pt
python -m src.compare
```

---

## Web app (React + FastAPI)

A full web app replaces the Gradio demo for presentations:

* `web/backend/main.py`: FastAPI server that loads the model from `checkpoints/` and serves the API and the built website.
* `web/frontend/`: React + TypeScript + Tailwind (Vite) source. The built site is in `web/frontend/dist`.

Run it (from this folder, with the requirements installed and the checkpoints in place):
```bash
python web/backend/main.py          # open http://127.0.0.1:8000
```
To change the frontend, run the API as above and, in a second terminal:
```bash
cd web/frontend
npm install
npm run dev                          # http://localhost:5173, live reload, proxies /api to :8000
npm run build                        # rebuild dist/ when you're done
```

## The innovation: open-world recognition

**Problem.** A normal 102-class classifier always answers with one of its 102 species, even when the photo shows a flower it has never seen (jasmine, marigold varieties common in India, a hibiscus cultivar) or something that isn't a flower. To add a new species, you also have to collect data and retrain.

**What we do.**
1. **Cosine classifier head.** Features and class weights are L2-normalised, so each species is a *prototype* direction in embedding space and the score is a cosine similarity.
2. **Open-set rejection.** If the best cosine similarity falls below a threshold calibrated on validation data (95% of known flowers accepted), the app answers "unknown flower". We compare this score with MSP and the energy score.
3. **Few-shot learning by weight imprinting** (Qi et al., CVPR 2018). A new species' prototype is the average embedding of k user photos, appended to the head. This involves no gradient descent and no GPU, and takes about a second.

**How we prove it works (`src/openworld.py`).** We train on 92 species and hide 10 completely. We then measure:
* **Open-set AUROC / FPR@95%TPR**: how well each score separates known from unseen species.
* **Few-shot accuracy for k = 1, 2, 5, 10, 20 photos**: accuracy on the new species alone, plus *generalised* accuracy where all 102 classes compete (to show old species aren't forgotten), averaged over 5 random trials.

Results are written to `outputs/10_openworld_holdout10/openworld/`.

## References
* Nilsback & Zisserman. *Automated Flower Classification over a Large Number of Classes.* ICVGIP 2008.
* He et al. *Deep Residual Learning.* CVPR 2016 · Tan & Le. *EfficientNet.* ICML 2019 · Liu et al. *A ConvNet for the 2020s.* CVPR 2022 · Dosovitskiy et al. *An Image is Worth 16x16 Words.* ICLR 2021
* Selvaraju et al. *Grad-CAM.* ICCV 2017
* Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017
* Hendrycks & Gimpel. *A Baseline for Detecting Misclassified and Out-of-Distribution Examples.* ICLR 2017 · Liu et al. *Energy-based Out-of-distribution Detection.* NeurIPS 2020
* Qi, Brown & Lowe. *Low-Shot Learning with Imprinted Weights.* CVPR 2018

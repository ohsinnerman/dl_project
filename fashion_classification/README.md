# 🛍️ StyleLens: Fashion Item Classification

Deep learning project (Roll No. 6, **Fashion Item Classification**). It has two parts:

* **Part A: the benchmark.** Fashion-MNIST, 10 clothing classes, comparing an MLP, CNNs and transfer learning.
* **Part C: search by words or a sketch.** CLIP is fine-tuned on product photos and their names, so you can type *"red dress for women"* or draw an outline and get matching products. It even recognises product types it was never trained on (zero-shot).
* **Part B: the real world.** About 44,000 real product photos from Myntra (*Fashion Product Images*). One **multi-task** network predicts **product type, colour, gender, usage and season**, and its embeddings power **"find similar products"** visual search. It ships as a web app.

The two parts are linked by a **domain-gap study**, which shows why a model that scores ~93% on Fashion-MNIST fails on real photos. That result motivates Part B.

## What's inside

| Part | Details |
|---|---|
| Datasets | **Fashion-MNIST**: 70k grayscale 28×28 images, 10 classes, split 54k/6k/10k. **Fashion Product Images (Small)**: ~44k colour photos with metadata, ~40 product types kept (≥150 images each), stratified 70/15/15 split |
| Models from scratch | MLP (no convolutions) · 3-block CNN with BatchNorm + GAP · ResNet-18 adapted for 28×28 (3×3 stem, no max-pool) |
| Transfer learning | EfficientNet-B0 (Fashion-MNIST upscaled to 96 px) · EfficientNet-B0 and ConvNeXt-Tiny on product photos |
| Multi-task learning | shared backbone + 5 heads; loss = CE(main) + 0.5·ΣCE(aux), with missing labels ignored |
| Training | AdamW, warm-up + cosine LR, discriminative LRs, label smoothing, mixed precision, early stopping |
| Ablations | augmentation on/off (CNN) · single-task vs multi-task (EfficientNet-B0) · MLP vs CNN vs ResNet vs pretrained |
| Evaluation | per-task accuracy + macro-F1, top-5, confusion matrix, most-confused pairs, hardest classes, error gallery |
| Explainability | **Grad-CAM** implemented from scratch |
| Calibration | temperature scaling, ECE, reliability diagram |
| **Innovation** | multi-task auto-tagging · visual similarity search (P@k, mAP@10, t-SNE) · domain-gap study · "not sure" open-set check |
| **Part C** | CLIP ViT-B/32 fine-tuned contrastively on photo–name pairs (text search, zero-shot types) + sketch encoder trained on auto-generated line drawings (sketch search) |
| Demo | React + FastAPI web app (photo / words / sketch search). A Gradio app is also included |

Colour is one of the labels we predict, so augmentation **never jitters hue or saturation**.

## Project structure
```
fashion_classification/
├── src/
│   ├── data.py         Fashion-MNIST + Fashion Product Images loaders, transforms, splits
│   ├── models.py       MLP, CNN, ResNet-18-small, timm backbones, multi-task / cosine heads
│   ├── train.py        single-/multi-task training loop
│   ├── evaluate.py     metrics, plots, Grad-CAM, calibration + open-set threshold
│   ├── gradcam.py      Grad-CAM
│   ├── retrieval.py    visual search evaluation + exports the app's search index
│   ├── domain_gap.py   Fashion-MNIST model vs real photos
│   ├── clip_search.py  Part C: text + sketch search (CLIP fine-tuning, sketch encoder)
│   └── compare.py      comparison tables / charts
├── web/                React frontend + FastAPI backend (main demo)
├── app/app.py          StyleLens Gradio demo
├── notebooks/fashion_classification.ipynb   one-click Kaggle/Colab training
├── run_all.py          runs every experiment (resumable)
├── checkpoints/        best.pt + calibration.json + gallery.pt for the app
└── results/            comparison tables + charts
```

## How to run

### 1. Train on Kaggle (free GPU)
1. Open `notebooks/fashion_classification.ipynb` in Kaggle. Set **GPU T4** and **Internet ON**.
2. Optionally, use *Add Input* to attach `fashion-product-images-small` (paramaggarwal). If you don't, it downloads automatically.
3. Run all cells. `MODE="--quick"` takes about 50 minutes; `MODE=""` runs the full suite in about 2 hours.
4. Download `stylelens_results.zip` and unzip it inside your local `fashion_classification` folder.

### 2. Run the app on your laptop (CPU is fine)
```bash
cd fashion_classification
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app/app.py                  # http://127.0.0.1:7860   (add --share for a public link)
```
The app needs only the files in `checkpoints/` (`best.pt`, `calibration.json`, `gallery.pt`, and `clip_index.pt` for words/sketch search). The search index (`gallery.pt`) contains thumbnails, so the 44k-image dataset isn't required.

### 3. Run locally / individual steps
```bash
python run_all.py --smoke          # 2-minute pipeline check, fake data, no downloads
python run_all.py --quick          # needs an NVIDIA GPU
python run_all.py --only-clip      # only Part C
python -m src.train --dataset fmnist --model cnn
python -m src.train --dataset products --model convnext_tiny --head cosine
python -m src.evaluate   --ckpt outputs/<run>/best.pt
python -m src.retrieval  --ckpt outputs/<products run>/best.pt
python -m src.domain_gap --fmnist-ckpt outputs/<fmnist run>/best.pt --products-ckpt outputs/<products run>/best.pt
python -m src.compare
```

## Experiments (`run_all.py`)

| Run | Question it answers |
|---|---|
| f01_mlp | How far do you get without convolutions? |
| f02_cnn | How well does a small CNN from scratch do (the benchmark model)? |
| f03_cnn_noaug | How much does data augmentation help? |
| f04_resnet18_small | Do residual connections and depth help on 28×28 images? |
| f05_efficientnet_b0 | Does ImageNet pre-training help on grayscale thumbnails? |
| p01_effnet_single | Product-type accuracy with a single task |
| p02_effnet_multitask | Same backbone, 5 tasks: does sharing help or hurt the main task? |
| p03_convnext_multitask | Final model (stronger backbone + cosine head), used by the app |
| c01_clip_search | Part C: does fine-tuning CLIP on our catalogue improve text search and zero-shot recognition, and can a sketch encoder search by drawing? |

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

## The innovation
1. **One network, five answers (multi-task learning).** A catalogue team needs type, colour, gender, usage and season tags. Instead of 5 models, one backbone with 5 heads gives all of them in one forward pass. p01 vs p02 measures the cost or benefit for the main task.
2. **Visual similarity search.** The embedding space places similar-looking products close together. We report precision@1/5/10 and mAP@10 for "same type", "same colour" and "same type + colour", and plot a t-SNE map. In the app, any photo returns similar catalogue items.
3. **Benchmark ≠ real world (domain-gap study).** We convert real product photos to Fashion-MNIST style (grayscale → 28×28 → inverted) and test the benchmark CNN on them. We expect its accuracy to drop sharply from its Fashion-MNIST score while the real-photo model stays high on the same images; `domain_gap.json` holds the measured numbers. This motivates why Part B exists.
4. **Search by words or a sketch (Part C).** CLIP is fine-tuned on ~31k photo–caption pairs with a symmetric contrastive loss, so text and images share one embedding space. A second image encoder learns to place automatically generated line drawings next to their photos, so a rough doodle finds real products. We report text→image Recall@K, zero-shot accuracy on seen and *never-trained* product types, and sketch→photo Recall@K against plain CLIP.
5. **Knowing when it doesn't know.** The cosine-similarity head plus a threshold calibrated on validation data makes the app answer *"not sure"* for unfamiliar items.

## References
* Xiao, Rasul & Vollgraf. *Fashion-MNIST.* arXiv:1708.07747, 2017 · Aggarwal. *Fashion Product Images (Small).* Kaggle, 2019
* He et al. *ResNet.* CVPR 2016 · Tan & Le. *EfficientNet.* ICML 2019 · Liu et al. *ConvNeXt.* CVPR 2022
* Caruana. *Multitask Learning.* Machine Learning, 1997
* Radford et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021 · Cherti et al. *Reproducible scaling laws for contrastive language-image learning (OpenCLIP).* CVPR 2023 · Chia et al. *Contrastive language and vision learning of general fashion concepts (FashionCLIP).* Scientific Reports 2022
* Selvaraju et al. *Grad-CAM.* ICCV 2017 · Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017
* van der Maaten & Hinton. *Visualizing Data using t-SNE.* JMLR 2008

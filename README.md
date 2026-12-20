# Deepfake Video Detection

[![CI](https://github.com/Tienndat2306/Deepfake_Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Tienndat2306/Deepfake_Detection/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end deepfake video detection system built with PyTorch. The pipeline covers raw video face extraction with MediaPipe BlazeFace, spatial-temporal deepfake classification using **EfficientNet-B4 + Transformer**, forensic evaluation (ROC-AUC, EER, AP, confusion matrix, failure analysis), and a **Flask web demo** for single-video inference.

## Table of Contents

- [Architecture](#architecture)
- [Evaluation Results](#evaluation-results)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Dataset & Pretrained Weights](#dataset--pretrained-weights)
- [Usage](#usage)
- [Tech Stack](#tech-stack)
- [Limitations & Ethical Notice](#limitations--ethical-notice)
- [License](#license)

---

## Architecture

```text
Input Video
  └──► Uniform Frame Sampling (OpenCV)
        └──► Face Detection & Alignment (MediaPipe BlazeFace)
              └──► Face Crop Sequence [B, T, 3, 256, 256]
                    └──► EfficientNet-B4 Spatial Feature Extractor (1792-d)
                          └──► Temporal Transformer Encoder (4 layers, 8 heads, d=512)
                                └──► Binary Classification Logit (Real / Fake)
```

| Component | Configuration |
| :--- | :--- |
| Spatial Backbone | EfficientNet-B4 (`timm`, 1792-d features) |
| Temporal Head | Pre-LN Transformer Encoder (4 layers, 8 heads, `d_model=512`, GELU) |
| Positional Encoding | Learnable sinusoidal encoding (`max_len=32`) |
| Input Tensor | 10 face-crop frames × `256 × 256` RGB |
| Loss & Optimization | Focal Loss with Label Smoothing (`γ=2.0`, `smoothing=0.1`), AdamW, Cosine LR with warmup, FP16 AMP |

---

## Evaluation Results

Evaluated on **2,055 held-out test videos** (669 Real, 1,386 Fake) using the best checkpoint (`epoch 38`, validation ROC-AUC `0.9770`):

| Metric | Test Set (n = 2,055) |
| :--- | :---: |
| **ROC-AUC** | **0.9670** |
| **Average Precision (AP)** | **0.9811** |
| **Equal Error Rate (EER)** | **0.0852** (threshold `0.5270`) |
| **Accuracy** (@ threshold `0.50`) | **91.78%** |
| **F1-Score** | **0.9383** |
| **Precision** | **94.97%** |
| **Recall (TPR)** | **92.71%** |
| **Specificity (TNR)** | **89.84%** |

### Training Curves

![Training and Validation Curves](docs/images/training_curves.png)

### Test ROC Curve & Confusion Matrix

| ROC Curve | Confusion Matrix |
| :---: | :---: |
| ![ROC Curve](docs/images/roc_curve.png) | ![Confusion Matrix](docs/images/confusion_matrix.png) |

---

## Repository Structure

```text
Deepfake_Detection/
├── .github/workflows/       # GitHub Actions CI (syntax check & smoke tests)
├── app/                     # Flask web demo (routes, inference service, templates, static assets)
├── checkpoints/             # Local model checkpoints (*.pth ignored by Git)
├── configs/                 # YAML configs for model, training, and augmentation
├── data/                    # PyTorch Dataset, DataModule, and Albumentations pipeline
├── dataset/                 # Processed face-crop dataset (ignored by Git)
├── docs/                    # Technical docs & visual figures
│   ├── images/              # Training curves, ROC curve, confusion matrix
│   └── architecture_handover.md
├── evaluation/              # Multi-clip evaluation, forensic metrics, plotting, failure analysis
├── inference/               # Inference-time face preprocessing helpers
├── models/                  # EfficientNet-B4 backbone, positional encoding, Transformer head
├── notebooks/               # Step-by-step notebooks (preprocess, EDA, train, evaluate, inference)
├── preprocess/              # Video sampling & MediaPipe BlazeFace face cropping
├── scripts/                 # Dataset audit/cleanup, stratified resplit, and leakage check utilities
├── tests/                   # Automated smoke tests (configs, metrics, model forward, Flask API)
├── training/                # Focal loss, Trainer loop, and CLI training entrypoint
├── app.py                   # Flask/WSGI application entrypoint
├── Dockerfile               # Production container image (gunicorn, CPU/CUDA ready)
├── .dockerignore            # Docker build context exclusions
├── .env.example             # Environment variable reference
├── pyproject.toml           # Project metadata, pytest, and ruff configuration
├── requirements.txt         # Python dependencies
└── LICENSE
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Tienndat2306/Deepfake_Detection.git
cd Deepfake_Detection
```

### 2. Create a virtual environment & install dependencies

```bash
python -m venv .venv
```

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies (for GPU training, install the matching CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first):

```bash
pip install -r requirements.txt
```

---

## Dataset & Pretrained Weights

Large binaries (`dataset/` and `checkpoints/*.pth`) are intentionally excluded from Git history.

### Processed Dataset

Download the preprocessed face-crop dataset from Google Drive:
- **[Download Processed Dataset (Google Drive)](https://drive.google.com/file/d/1lvF5k03NnnbD6QouUDCGSr-shstcV69o/view?usp=sharing)**

Extract it into `dataset/` with the following video-level split structure (prevents frame-level data leakage across splits):

```text
dataset/
├── train/
│   ├── Real/<video_id>/*.jpg
│   └── Fake/<video_id>/*.jpg
├── val/
│   ├── Real/<video_id>/*.jpg
│   └── Fake/<video_id>/*.jpg
└── test/
    ├── Real/<video_id>/*.jpg
    └── Fake/<video_id>/*.jpg
```

### Model Checkpoint

Download the pretrained checkpoint (`v1.0.0`, 119.4 MB) directly from **[GitHub Releases](https://github.com/Tienndat2306/Deepfake_Detection/releases/tag/v1.0.0)** and place it in `checkpoints/`:

- **Linux / macOS / Git Bash:**
  ```bash
  curl -L -o checkpoints/dfdc_efficientnet_transformer_v1_best_epoch038_auc0_976999.pth \
    https://github.com/Tienndat2306/Deepfake_Detection/releases/download/v1.0.0/dfdc_efficientnet_transformer_v1_best_epoch038_auc0_976999.pth
  ```
- **Windows (PowerShell):**
  ```powershell
  Invoke-WebRequest -Uri "https://github.com/Tienndat2306/Deepfake_Detection/releases/download/v1.0.0/dfdc_efficientnet_transformer_v1_best_epoch038_auc0_976999.pth" -OutFile "checkpoints/dfdc_efficientnet_transformer_v1_best_epoch038_auc0_976999.pth"
  ```

The web demo and evaluation script automatically resolve checkpoints from `configs/train_config.yaml` (`checkpoint.save_dir: "checkpoints"`). When running via Docker, the container also auto-downloads the `v1.0.0` checkpoint on startup if `checkpoints/` is empty.

---

## Usage

### 1. Preprocess Raw Videos

Extract aligned face crops from raw video folders:

```bash
python preprocess/preprocess.py \
  --input_dir path/to/raw/Fake \
  --output_dir dataset/train \
  --label Fake \
  --samples_per_video 10
```

Run `python preprocess/preprocess.py --help` for all options.

### 2. Dataset Quality Audit & Resplit Utilities

```bash
# Audit low-quality / blurry / empty face folders (add --delete to remove flagged folders)
python scripts/clean_processed_dataset.py --output-dir dataset

# Stratified 70/15/15 video-level resplit (preview with --dry-run)
python scripts/resplit_dataset.py --src-train dataset/train --src-val dataset/val --dst dataset_resplit --dry-run

# Verify zero video-ID overlap between train and val splits (Linux/macOS/Git Bash)
bash scripts/check_data_leakage.sh dataset
```

### 3. Train Model

Configuration files live under `configs/`:
- `configs/train_config.yaml` — dataset paths, optimizer, LR schedule, focal loss, early stopping, checkpointing
- `configs/model_config.yaml` — EfficientNet & Transformer architecture (`full` and `lightweight` presets)
- `configs/aug_config.yaml` — face crop parameters and Albumentations (including JPEG compression augmentation)

```bash
# Start training
python training/train.py --config configs/train_config.yaml

# Resume from an existing checkpoint
python training/train.py --config configs/train_config.yaml --resume checkpoints/last.pth
```

### 4. Evaluate Model

```bash
python evaluation/evaluate.py \
  --config configs/train_config.yaml \
  --checkpoint checkpoints/dfdc_efficientnet_transformer_v1_best_epoch038_auc0_976999.pth \
  --data_dir dataset/test \
  --output_dir reports/evaluation
```

Exports metrics summary, ROC curve, confusion matrix, and top-k false positive / false negative failure reports.

### 5. Run Web Demo (Flask)

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser to upload a video (with **Fast Scan** 1-clip or **Deep Scan** 3-clip multi-clip averaging), inspect Real/Fake probabilities, per-clip breakdown, interactive keyframe seeking with **Grad-CAM Focus Maps**, or manage past analyses with auto-cleanup in `/archive`.

#### Dashboard & Focus Map
![Web Demo Dashboard](docs/images/dashboard.png)

#### Analysis Archive & Storage Monitor
![Analysis Archive](docs/images/archive.png)

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` or `/dashboard` | `GET` | Interactive web UI (Fast/Deep Scan selector, `?mode=deep`, `?session=<id>`) |
| `/archive` | `GET` | Analysis history page (storage monitor, search, filter, view, export JSON, delete) |
| `/api/health` | `GET` | Service status, active device, and supported scan modes |
| `/api/analyze` | `POST` | Upload video (`video`, optional `scan_mode=fast\|deep`) and run inference + Grad-CAM |
| `/api/sessions` | `GET` / `DELETE` | List/filter saved analysis sessions (with storage stats) or clear all history |
| `/api/session/<session_id>` | `GET` / `DELETE` | Load or delete a specific analysis session and its uploaded video |

### 6. Run with Docker (Production / Hugging Face Spaces)

Build and run the containerized web app with `gunicorn`, mounting your local `checkpoints/` directory:

```bash
docker build -t deepfake-lab .
docker run -p 7860:7860 \
  -v "$(pwd)/checkpoints:/app/checkpoints:ro" \
  -e DECISION_THRESHOLD=0.527 \
  deepfake-lab
```

Then open `http://127.0.0.1:7860`. See [.env.example](.env.example) for all supported environment variables (`HOST`, `PORT`, `FLASK_DEBUG`, `CHECKPOINT_PATH`, `DEVICE`, `DECISION_THRESHOLD`, `ARCHIVE_MAX_SESSIONS`, `ARCHIVE_MAX_MB`).

### 7. Run Tests

```bash
pytest
```

---

## Tech Stack

- **Deep Learning:** PyTorch, Torchvision, `timm`
- **Computer Vision & Preprocessing:** OpenCV, MediaPipe (BlazeFace), Albumentations, Pillow
- **Evaluation & Visualization:** scikit-learn, NumPy, Pandas, Matplotlib, Seaborn
- **Web Backend & UI:** Flask, Werkzeug, Jinja2

---

## Limitations & Ethical Notice

- **Research & Demonstration Only:** This project is built for academic research and portfolio demonstration; predictions should not be used as standalone legal or high-stakes forensic evidence.
- **Face Detection Dependency:** Detection quality degrades on extreme occlusion, heavy motion blur, very low-resolution faces, or videos with multiple overlapping subjects.
- **Threshold Calibration:** The Flask demo defaults to a decision threshold of `0.50`; deployment on new domains should recalibrate the operating threshold (e.g., EER or F1-optimal threshold) on a representative validation set.
- **Cross-Dataset Generalization:** Reported metrics reflect held-out splits from the project dataset; generalization to unseen generation methods (e.g., newer diffusion-based face swaps or heavy social-media re-encoding) requires additional external benchmarking.

---

## License

This project is licensed under the [MIT License](LICENSE).

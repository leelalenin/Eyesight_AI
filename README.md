# EYESIGHT AI 👁️
### Vision Transformer-Based Retinal Disease Detection from Fundus Images

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **⚕️ Medical Disclaimer**: This project is for research and educational purposes only. It is not a substitute for professional clinical diagnosis.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Detectable Conditions](#detectable-conditions)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Training](#training)
- [Streamlit App](#streamlit-app)
- [Evaluation Metrics](#evaluation-metrics)
- [Deployment](#deployment)

---

## Overview

**EYESIGHT AI** is a deep learning system that classifies retinal fundus photographs into five diagnostic categories using a **Vision Transformer (ViT-B16)** backbone with transfer learning. The system includes:

- 🧠 **ViT-B16** pretrained backbone (ImageNet-21k weights) via `vit-keras`
- 🔁 **Two-phase transfer learning**: frozen warm-up → partial fine-tuning
- 🔥 **Grad-CAM / Gradient Saliency** explainability heatmaps
- 📊 **Streamlit web app** with real-time diagnosis + confidence scores
- 📈 **Full evaluation pipeline**: confusion matrix, accuracy/loss graphs, classification report

---

## Detectable Conditions

| Class | Description |
|-------|-------------|
| ✅ Normal | Healthy retina, no pathology |
| ⚠️ Diabetic Retinopathy | Retinal vessel damage from diabetes |
| 🔴 Glaucoma | Optic nerve damage from elevated eye pressure |
| 🔵 Cataract | Clouding of the eye's crystalline lens |
| 🟣 AMD | Age-related Macular Degeneration — central vision loss |

---

## Project Structure

```
EYESIGHT_AI/
│
├── dataset/                    # Place Kaggle dataset here
│   ├── Normal/
│   ├── Diabetic_Retinopathy/
│   ├── Glaucoma/
│   ├── Cataract/
│   └── AMD/
│
├── model/
│   ├── vit_model.keras         # Saved model (generated after training)
│   ├── checkpoint_warmup.keras
│   ├── checkpoint_finetune.keras
│   └── metrics/
│       ├── training_curves.png
│       ├── confusion_matrix.png
│       ├── classification_report.txt
│       └── training_history.csv
│
├── training_script.py          # Full ViT training pipeline
├── heatmap.py                  # Grad-CAM explainability
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## Architecture

### Vision Transformer (ViT-B16)

```
Input Image (224×224×3)
        ↓
Patch Embedding (196 patches of 16×16)
        ↓
Positional Encoding
        ↓
× 12 Transformer Encoder Blocks
  ├── Multi-Head Self-Attention (12 heads)
  └── MLP (hidden_dim=3072)
        ↓
Global Average Pooling
        ↓
Dense(512, ReLU) → BatchNorm → Dropout(0.4)
        ↓
Dense(256, ReLU) → Dropout(0.3)
        ↓
Dense(5, Softmax)
        ↓
  [Normal | DR | Glaucoma | Cataract | AMD]
```

### Transfer Learning Strategy

| Phase | Backbone State | LR | Epochs |
|-------|---------------|-----|--------|
| 1 — Warm-up | Fully frozen | `1e-3` | 10 |
| 2 — Fine-tune | Top-4 layers unfrozen | `5e-5` | 20 |

### Loss Function
- **Categorical Cross-Entropy** with **label smoothing (0.1)** to prevent overconfidence
- **Class weights** computed automatically to handle dataset imbalance

### Explainability
- **Grad-CAM** — gradient of predicted class w.r.t. last convolutional feature map (CNN backbones)
- **Gradient Saliency** — `|∂score/∂input|` averaged over channels (ViT / any model)
- Heatmaps are overlaid using OpenCV JET colormap at 45% opacity

---

## Dataset

### Recommended Dataset (Kaggle)

**Eye Diseases Classification** by Gunavenkat Doddi:
```bash
kaggle datasets download -d gunavenkatdoddi/eye-diseases-classification
```
Contains ~4,217 images across 4 classes: Normal, DR, Glaucoma, Cataract.

**For AMD (5th class)**, use:
```bash
kaggle datasets download -d andrewmvd/retinal-disease-classification
```

### Dataset Layout After Download
```
dataset/
├── Normal/          (~1,000 images)
├── Diabetic_Retinopathy/  (~1,000 images)
├── Glaucoma/        (~1,000 images)
├── Cataract/        (~1,000 images)
└── AMD/             (~500 images)
```

> 📁 The training script auto-discovers class folders. Folder names = class labels.

---

## Setup & Installation

### Prerequisites
- Python 3.10 or 3.11
- pip
- (Recommended) NVIDIA GPU with CUDA 11.8+ / 12.x

### 1. Clone / navigate to project
```bash
cd EYESIGHT_AI
```

### 2. Create virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ **GPU users**: Install the GPU-compatible TensorFlow build:
> ```bash
> pip install tensorflow[and-cuda]>=2.13.0
> ```
py -3.10 -m venv venv
venv\Scripts\Activate.ps1py -3.10 -m venv venvpy -3.10 -m venv venv
### 4. Download the dataset
```bash
# Install Kaggle CLI
pip install kaggle

# Place your kaggle.json API key in ~/.kaggle/kaggle.json
# Download dataset
kaggle datasets download -d gunavenkatdoddi/eye-diseases-classification -p dataset/ --unzip
```

---

## Usage

### Quick Start (Demo Mode — no model needed)
```bash
streamlit run app.py
```
The app launches at `http://localhost:8501` in **demo mode** — you can upload images and see the UI immediately.

### Full Mode (with trained model)
1. Train the model (see [Training](#training))
2. Launch: `streamlit run app.py`

---

## Training

### Local Machine
```bash
python training_script.py
```

### Google Colab
```python
# Cell 1 — Mount Drive & install deps
from google.colab import drive
drive.mount('/content/drive')
!pip install vit-keras tensorflow opencv-python-headless streamlit

# Cell 2 — Upload or download dataset into /content/EYESIGHT_AI/dataset/
!kaggle datasets download -d gunavenkatdoddi/eye-diseases-classification \
    -p /content/EYESIGHT_AI/dataset/ --unzip

# Cell 3 — Run training
%cd /content/EYESIGHT_AI
!python training_script.py

# Cell 4 — Copy model to Drive
!cp -r model/ /content/drive/MyDrive/EYESIGHT_AI_model/
```

### Training Output
After training, the following files are generated automatically:
```
model/
├── vit_model.keras               ← final saved model
├── checkpoint_warmup.keras       ← best checkpoint from phase 1
├── checkpoint_finetune.keras     ← best checkpoint from phase 2
└── metrics/
    ├── training_curves.png       ← accuracy & loss plots
    ├── confusion_matrix.png      ← test set confusion matrix
    ├── classification_report.txt ← precision / recall / F1
    └── training_history.csv      ← epoch-by-epoch log
```

### Expected Training Time
| Hardware | Estimated Time |
|----------|---------------|
| NVIDIA RTX 3060 (GPU) | ~45 min |
| Google Colab (T4 GPU) | ~60 min |
| CPU only | ~6–10 hours |

---

## Streamlit App

### Pages

#### 🔬 Diagnosis
1. Upload a retinal fundus image (JPG / PNG / TIFF)
2. Click **"Analyze Image"**
3. View:
   - **Predicted disease** with confidence percentage
   - **Per-class confidence bar chart**
   - **Grad-CAM heatmap** overlaid on the original image

#### 📊 Model Metrics
- Training accuracy & loss curves (interactive)
- Confusion matrix heatmap
- Full classification report (precision / recall / F1 per class)

#### ℹ️ About
- Architecture explanation
- Dataset information
- Technology stack

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Overall proportion of correct predictions |
| Precision | TP / (TP + FP) per class |
| Recall | TP / (TP + FN) per class |
| F1-Score | Harmonic mean of precision and recall |
| AUC-ROC | Area under the ROC curve (tracked during training) |
| Confusion Matrix | Full N×N matrix of predictions vs ground truth |

### Expected Performance (approximate, dataset-dependent)
| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Normal | ~0.93 | ~0.95 | ~0.94 |
| Diabetic Retinopathy | ~0.89 | ~0.87 | ~0.88 |
| Glaucoma | ~0.85 | ~0.83 | ~0.84 |
| Cataract | ~0.92 | ~0.91 | ~0.91 |
| AMD | ~0.80 | ~0.78 | ~0.79 |

---

## Deployment

### Local Deployment
```bash
streamlit run app.py --server.port 8501
```

### Streamlit Community Cloud (Free Hosting)

1. Push your project to GitHub:
   ```bash
   git init
   git add .
   git commit -m "EYESIGHT AI initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/eyesight-ai.git
   git push -u origin main
   ```

2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select your repo and set **Main file path** → `EYESIGHT_AI/app.py`
4. Upload your trained `vit_model.keras` to the repo or use Git LFS

> **Note**: The app runs in Demo Mode on Streamlit Cloud unless `model/vit_model.keras` is present.

### Docker (Optional)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```

```bash
docker build -t eyesight-ai .
docker run -p 8501:8501 eyesight-ai
```

---

## Acknowledgements

- **ViT-B16** pretrained weights: [vit-keras](https://github.com/faustomorales/vit-keras)
- **Dataset**: [Eye Diseases Classification — Kaggle](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)
- **Grad-CAM** methodology: Selvaraju et al. (2017)
- **Attention Rollout**: Abnar & Zuidema (2020)

---

## License

MIT License — free for research and educational use.

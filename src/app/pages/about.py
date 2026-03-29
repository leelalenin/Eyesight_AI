"""
EYESIGHT AI — src/app/pages/about.py
=======================================
About page: architecture explanation, dataset info, tech stack, arch diagram.

Functions:
  page_about          — Main about page renderer
  _render_arch_diagram — Matplotlib box-and-arrow ViT pipeline diagram
"""

import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def page_about():
    st.markdown("""
    <div class="hero-header">
        <h1>ℹ️ About EYESIGHT AI</h1>
        <p>Architecture · Dataset · Technology Stack</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ## 🧠 Architecture: Vision Transformer (ViT)

    EYESIGHT AI uses the **Vision Transformer (ViT-B16)** as its backbone — 
    a groundbreaking architecture that applies the Transformer attention mechanism 
    directly to image patches, replacing traditional convolutional networks.

    ### How it works
    1. **Patch Embedding**: The 224×224 retinal image is divided into 16×16 patches (196 patches total).
    2. **Positional Encoding**: Each patch receives a positional embedding to retain spatial information.
    3. **Transformer Encoder**: 12 layers of Multi-Head Self-Attention + MLP blocks process the patches.
    4. **Classification Head**: A custom Dense network maps transformer features → 5-class softmax output.
    5. **Explainability**: Grad-CAM / Gradient Saliency highlights which patches influenced the prediction.

    ### Transfer Learning Strategy
    | Phase | Backbone | Learning Rate | Epochs |
    |-------|----------|--------------|--------|
    | Warm-up | Frozen | 1e-3 | 10 |
    | Fine-tune | Top-4 layers unfrozen | 5e-5 | 20 |

    ---

    ## 📦 Dataset

    The model is trained on public Kaggle datasets:
    - **Eye Diseases Classification** — 4 classes (Normal, DR, Glaucoma, Cataract)
    - **AMD dataset** — Additional AMD images

    Download: `kaggle datasets download gunavenkatdoddi/eye-diseases-classification`

    ---

    ## 🛠️ Technology Stack
    | Component | Technology |
    |-----------|-----------|\n    | Deep Learning | TensorFlow 2.x / Keras |
    | ViT Backbone | vit-keras (ViT-B16, ImageNet-21k) |
    | Explainability | Grad-CAM + Gradient Saliency |
    | Image Processing | OpenCV, Pillow |
    | Web App | Streamlit |
    | Visualizations | Matplotlib, Seaborn |

    ---

    ## 📋 Evaluation Metrics
    - **Accuracy** — Overall classification accuracy
    - **Precision / Recall / F1** — Per-class breakdown
    - **AUC-ROC** — Discriminative ability
    - **Confusion Matrix** — Error pattern analysis
    """)

    # Architecture diagram
    st.markdown("---")
    st.markdown("## 🏗️ Model Architecture Diagram")
    _render_arch_diagram()


def _render_arch_diagram():
    """Simple matplotlib diagram of the ViT pipeline."""
    fig, ax = plt.subplots(figsize=(14, 3), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    ax.axis("off")

    boxes = [
        ("Retinal\nImage", "#1565C0"),
        ("Patch\nEmbedding\n(16×16)", "#0277BD"),
        ("Positional\nEncoding", "#00838F"),
        ("× 12 Transformer\nBlocks (ViT-B16)", "#2E7D32"),
        ("Global\nAvg Pool", "#F57F17"),
        ("Dense\nHead", "#E65100"),
        ("5-Class\nSoftmax", "#B71C1C"),
    ]

    for i, (label, color) in enumerate(boxes):
        x = 0.05 + i * 0.135
        box = plt.Rectangle((x, 0.2), 0.12, 0.6, color=color, transform=ax.transAxes, zorder=2)
        ax.add_patch(box)
        ax.text(x + 0.06, 0.5, label, transform=ax.transAxes,
                ha="center", va="center", color="white", fontsize=8,
                fontweight="bold", zorder=3)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + 0.13, 0.5), xytext=(x + 0.12, 0.5),
                        xycoords="axes fraction", textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

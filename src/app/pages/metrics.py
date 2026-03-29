"""
EYESIGHT AI — src/app/pages/metrics.py
========================================
Model Metrics page: training curves, confusion matrix, classification report.

Functions:
  page_metrics               — Main metrics page renderer
  _render_placeholder_metrics — Example charts shown before training is done
"""

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR    = Path(__file__).parent.parent.parent.parent.resolve()   # → EYESIGHT_AI/
METRICS_DIR = BASE_DIR / "model" / "metrics"

CLASS_NAMES = [
    "Normal",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Cataract",
    "AMD (Macular Degeneration)",
]


def page_metrics():
    st.markdown("""
    <div class="hero-header">
        <h1>📊 Model Performance Metrics</h1>
        <p>Training history · Confusion Matrix · Classification Report</p>
    </div>
    """, unsafe_allow_html=True)

    curves_path = METRICS_DIR / "training_curves.png"
    cm_path     = METRICS_DIR / "confusion_matrix.png"
    report_path = METRICS_DIR / "classification_report.txt"

    has_metrics = curves_path.exists() or cm_path.exists()

    if not has_metrics:
        st.warning("No metrics found yet. Train the model first: `python training_script.py`")
        _render_placeholder_metrics()
        return

    # ---------------------------------------------------------------------- #
    #  Training Curves                                                        #
    # ---------------------------------------------------------------------- #
    if curves_path.exists():
        st.markdown("### 📈 Training History")
        st.image(str(curves_path), use_container_width=True)

        # Also render interactive charts from CSV if available
        csv_path = METRICS_DIR / "training_history.csv"
        if csv_path.exists():
            import pandas as pd
            df = pd.read_csv(csv_path)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Accuracy**")
                acc_df = df[["accuracy", "val_accuracy"]].rename(
                    columns={"accuracy": "Train", "val_accuracy": "Validation"}
                )
                st.line_chart(acc_df)
            with c2:
                st.markdown("**Loss**")
                loss_df = df[["loss", "val_loss"]].rename(
                    columns={"loss": "Train", "val_loss": "Validation"}
                )
                st.line_chart(loss_df)

    st.markdown("---")

    # ---------------------------------------------------------------------- #
    #  Confusion Matrix                                                       #
    # ---------------------------------------------------------------------- #
    if cm_path.exists():
        st.markdown("### 🎯 Confusion Matrix")
        st.image(str(cm_path), use_container_width=True)

    st.markdown("---")

    # ---------------------------------------------------------------------- #
    #  Classification Report                                                  #
    # ---------------------------------------------------------------------- #
    if report_path.exists():
        st.markdown("### 📋 Classification Report")
        with open(report_path) as f:
            report_text = f.read()
        st.code(report_text, language="text")


def _render_placeholder_metrics():
    """Show example/placeholder metric visualizations when no training has been done."""
    st.markdown("---")
    st.markdown("#### 📖 Example: What these metrics will look like after training")

    # Placeholder accuracy/loss curves
    epochs = range(1, 21)
    np.random.seed(42)
    train_acc = np.clip(np.cumsum(np.random.uniform(0.02, 0.05, 20)), 0, 0.97)
    val_acc   = np.clip(train_acc - np.random.uniform(0.01, 0.05, 20), 0, 0.95)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor="#0e1117")
    for ax in axes:
        ax.set_facecolor("#0e1117")
        ax.tick_params(colors="white")
        ax.spines["bottom"].set_color("#444")
        ax.spines["left"].set_color("#444")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].plot(epochs, train_acc, label="Train Acc", color="#2196F3", linewidth=2)
    axes[0].plot(epochs, val_acc,   label="Val Acc",   color="#FF5722", linewidth=2)
    axes[0].set_title("Accuracy (Example)", color="white")
    axes[0].legend(facecolor="#1e1e1e", labelcolor="white")
    axes[0].set_xlabel("Epoch", color="white")

    train_loss = 2.0 * np.exp(-0.15 * np.array(list(epochs)))
    val_loss   = train_loss + np.random.uniform(0.05, 0.15, 20)
    axes[1].plot(epochs, train_loss, label="Train Loss", color="#4CAF50", linewidth=2)
    axes[1].plot(epochs, val_loss,   label="Val Loss",   color="#F44336", linewidth=2)
    axes[1].set_title("Loss (Example)", color="white")
    axes[1].legend(facecolor="#1e1e1e", labelcolor="white")
    axes[1].set_xlabel("Epoch", color="white")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Placeholder confusion matrix
    st.markdown("#### Example Confusion Matrix")
    n = len(CLASS_NAMES)
    cm_data = np.diag([40, 35, 30, 38, 25])
    np.fill_diagonal(cm_data, [40, 35, 30, 38, 25])
    for i in range(n):
        for j in range(n):
            if i != j:
                cm_data[i, j] = np.random.randint(0, 5)

    fig2, ax = plt.subplots(figsize=(7, 5), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    im = ax.imshow(cm_data, cmap="Blues")
    fig2.colorbar(im)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    short_names = ["Normal", "DR", "Glaucoma", "Cataract", "AMD"]
    ax.set_xticklabels(short_names, rotation=30, ha="right", color="white")
    ax.set_yticklabels(short_names, color="white")
    ax.set_title("Confusion Matrix (Example)", color="white")
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("True", color="white")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm_data[i, j]), ha="center", va="center",
                    color="white" if cm_data[i, j] < 30 else "black", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

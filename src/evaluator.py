"""
EYESIGHT AI — src/evaluator.py
================================
Post-training evaluation: metric plots and confusion matrix.

Functions:
  save_training_plots — Save merged warm-up + fine-tune accuracy/loss plot
  evaluate_model      — Run test-set evaluation, save report + confusion matrix
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend for server / Colab
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

from src.config import METRICS_DIR, HISTORY_PATH


def save_training_plots(history_warmup, history_finetune):
    """Concatenate warm-up and fine-tuning histories and save plots."""
    # Merge metric lists
    metrics = {}
    for key in ["accuracy", "val_accuracy", "loss", "val_loss"]:
        metrics[key] = (
            history_warmup.history.get(key, []) +
            history_finetune.history.get(key, [])
        )

    # Save to CSV
    pd.DataFrame(metrics).to_csv(HISTORY_PATH, index=False)
    print(f"[Eval] Training history saved to {HISTORY_PATH}")

    epochs = range(1, len(metrics["accuracy"]) + 1)
    warmup_end = len(history_warmup.history.get("accuracy", []))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("EYESIGHT AI — Training History", fontsize=14, fontweight="bold")

    # Accuracy plot
    ax1.plot(epochs, metrics["accuracy"],     label="Train Accuracy", color="#2196F3")
    ax1.plot(epochs, metrics["val_accuracy"], label="Val Accuracy",   color="#FF5722")
    ax1.axvline(x=warmup_end, color="gray", linestyle="--", label="Fine-tune start")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Loss plot
    ax2.plot(epochs, metrics["loss"],     label="Train Loss", color="#4CAF50")
    ax2.plot(epochs, metrics["val_loss"], label="Val Loss",   color="#F44336")
    ax2.axvline(x=warmup_end, color="gray", linestyle="--", label="Fine-tune start")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = METRICS_DIR / "training_curves.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Training curves saved to {plot_path}")


def evaluate_model(model, test_ds, class_names):
    """Evaluate on test set and save confusion matrix + classification report."""
    print("\n[Eval] Evaluating on test set...")
    y_true, y_pred = [], []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds,   axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n[Eval] Classification Report:\n")
    print(report)
    with open(METRICS_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("EYESIGHT AI — Confusion Matrix", fontsize=13, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    cm_path = METRICS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Eval] Confusion matrix saved to {cm_path}")

    return y_true, y_pred

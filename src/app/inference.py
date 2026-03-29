"""
EYESIGHT AI — src/app/inference.py
=====================================
Inference helpers for the Streamlit app: real model predictions,
heatmap generation, and demo-mode synthetic outputs.

Functions:
  run_inference  — Preprocess image and run trained model
  get_heatmap    — Call heatmap module, return (PIL image, method name)
  demo_predict   — Deterministic synthetic prediction for demo mode
  demo_heatmap   — Synthetic radial-gradient heatmap for demo mode
"""

import sys
import numpy as np
import streamlit as st
from pathlib import Path
from PIL import Image
from src.config import IMAGE_SIZE

# App-level class names (display format)
CLASS_NAMES = [
    "Normal",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Cataract",
    "AMD (Macular Degeneration)",
]

BASE_DIR = Path(__file__).parent.parent.parent.resolve()   # → EYESIGHT_AI/


def run_inference(model, pil_image: Image.Image) -> dict:
    """Preprocess image, run model, return predictions dict."""
    import tensorflow as tf
    img = pil_image.convert("RGB").resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    tensor = tf.expand_dims(arr, axis=0)
    preds = model.predict(tensor, verbose=0)[0]
    top_idx = int(np.argmax(preds))

    # Map to class names (use however many classes the model has)
    n = len(preds)
    names = CLASS_NAMES[:n] if n <= len(CLASS_NAMES) else CLASS_NAMES + [f"Class_{i}" for i in range(len(CLASS_NAMES), n)]

    return {
        "class"      : names[top_idx],
        "confidence" : float(preds[top_idx]),
        "scores"     : {names[i]: float(preds[i]) for i in range(n)},
        "class_index": top_idx,
    }


def get_heatmap(model, pil_image: Image.Image) -> tuple:
    """Generate heatmap overlay; returns (pil_heatmap, method_name)."""
    try:
        sys.path.insert(0, str(BASE_DIR))
        from heatmap import generate_heatmap
        heatmap_img, method, _ = generate_heatmap(model, pil_image, method="auto")
        return heatmap_img, method
    except Exception as e:
        st.warning(f"Heatmap generation encountered an issue: {e}")
        return None, "N/A"


def demo_predict(pil_image: Image.Image) -> dict:
    """Return a deterministic fake prediction for demo purposes."""
    # Use image pixel mean to pseudo-randomize the result
    arr = np.array(pil_image.convert("RGB"), dtype=np.float32)
    seed_val = int(arr.mean()) % len(CLASS_NAMES)
    scores = np.array([0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    scores[seed_val] = 0.80
    scores /= scores.sum()
    return {
        "class"      : CLASS_NAMES[seed_val],
        "confidence" : float(scores[seed_val]),
        "scores"     : {CLASS_NAMES[i]: float(scores[i]) for i in range(len(CLASS_NAMES))},
        "class_index": seed_val,
    }


def demo_heatmap(pil_image: Image.Image) -> Image.Image:
    """Generate a synthetic gradient heatmap for demo display."""
    img = pil_image.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0

    h, w = arr.shape[:2]
    # Create a radial gradient as a stand-in heatmap
    cx, cy = w // 2, h // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    heatmap = np.exp(-dist / (max(h, w) * 0.35))
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

    import cv2
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = (0.45 * colored_rgb + 0.55 * (arr * 255)).astype(np.uint8)
    return Image.fromarray(overlay)

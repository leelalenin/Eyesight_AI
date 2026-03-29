"""
EYESIGHT AI — heatmap.py  (Entry Point)
=========================================
Explainability module providing two complementary techniques:

1. **Attention Rollout** — mathematically correct for Vision Transformers.
   Propagates self-attention weights through all transformer blocks to
   produce a saliency map showing which image patches the model focused on.

2. **Grad-CAM** — gradient-based heatmap; used as fallback for CNN
   backbones (EfficientNet) and for generating layer-specific maps.

Both methods return a `PIL.Image` with the heatmap overlaid on the
original retinal image, ready for direct display in Streamlit.

Run standalone:
    python heatmap.py <path/to/retinal_image.jpg>
"""

import io
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

# src explainability submodules
from src.explainability.utils    import preprocess_image, _apply_colormap_overlay, IMG_SIZE
from src.explainability.saliency import _extract_attention_weights, attention_rollout, _gradient_saliency
from src.explainability.gradcam  import _find_last_conv_layer, grad_cam


# =========================================================================== #
#  CLASS NAMES (display format)                                                #
# =========================================================================== #

CLASS_NAMES = [
    "Normal",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Cataract",
    "AMD",
]


# =========================================================================== #
#  PUBLIC API — AUTO-SELECT best technique                                     #
# =========================================================================== #

def generate_heatmap(
    model: keras.Model,
    pil_image: Image.Image,
    method: str = "auto",
) -> tuple:
    """
    Generate an explainability heatmap for the given image.

    Args:
        model     : Loaded Keras model.
        pil_image : Input PIL image.
        method    : "auto" | "gradcam" | "saliency"
                    "auto" uses Grad-CAM for CNNs, saliency for ViTs.

    Returns:
        (heatmap_pil_image, method_used, prediction_info)
        prediction_info = {"class": str, "confidence": float, "scores": list}
    """
    input_tensor = preprocess_image(pil_image)
    preds = model.predict(input_tensor, verbose=0)[0]
    top_idx = int(np.argmax(preds))

    pred_info = {
        "class"      : CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"Class_{top_idx}",
        "confidence" : float(preds[top_idx]),
        "scores"     : preds.tolist(),
        "class_index": top_idx,
    }

    # Choose method
    has_conv = _find_last_conv_layer(model) is not None

    if method == "gradcam" or (method == "auto" and has_conv):
        heatmap = grad_cam(model, pil_image)
        used    = "Grad-CAM"
    else:
        heatmap = _gradient_saliency(model, pil_image)
        used    = "Gradient Saliency"

    return heatmap, used, pred_info


# =========================================================================== #
#  STANDALONE TEST                                                             #
# =========================================================================== #

if __name__ == "__main__":
    model_path = Path(__file__).parent / "model" / "vit_model.keras"
    if not model_path.exists():
        print("Model not found. Train first with: python training_script.py")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: python heatmap.py <path/to/retinal_image.jpg>")
        sys.exit(1)

    img_path = sys.argv[1]
    print(f"[Heatmap] Loading image: {img_path}")
    img = Image.open(img_path)

    print("[Heatmap] Loading model...")
    model = keras.models.load_model(str(model_path))

    heatmap, method, info = generate_heatmap(model, img, method="auto")

    print(f"[Result] Class     : {info['class']}")
    print(f"[Result] Confidence: {info['confidence']:.2%}")
    print(f"[Result] Method    : {method}")

    out_path = Path(img_path).stem + "_heatmap.png"
    heatmap.save(out_path)
    print(f"[Heatmap] Saved to: {out_path}")

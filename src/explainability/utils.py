"""
EYESIGHT AI — src/explainability/utils.py
==========================================
Shared image preprocessing and heatmap overlay utilities.

Functions:
  preprocess_image         — Resize + normalize PIL image → TF tensor
  _apply_colormap_overlay  — Blend JET colormap heatmap over original image
"""

import numpy as np
import cv2
import tensorflow as tf
from PIL import Image


IMG_SIZE = (224, 224)


def preprocess_image(pil_image: Image.Image) -> tf.Tensor:
    """
    Resize and normalize a PIL image ready for model inference.

    Args:
        pil_image: Input PIL Image (any mode).

    Returns:
        Tensor of shape (1, 224, 224, 3), values in [0, 1].
    """
    img = pil_image.convert("RGB").resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return tf.expand_dims(arr, axis=0)   # (1, H, W, 3)


def _apply_colormap_overlay(
    original_np: np.ndarray,
    heatmap_np:  np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """
    Overlay a single-channel [0,1] heatmap on the original image.

    Args:
        original_np : uint8 (H, W, 3) array of the original image.
        heatmap_np  : float32 (H, W) saliency values in [0, 1].
        alpha       : blending factor for heatmap over image.

    Returns:
        PIL.Image with heatmap blended over the original.
    """
    # Resize heatmap to match original image
    h, w = original_np.shape[:2]
    heatmap_resized = cv2.resize(heatmap_np, (w, h))

    # Normalize to [0, 255] and apply JET colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)   # BGR
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)           # → RGB

    # Blend
    overlay = (alpha * colored_rgb + (1 - alpha) * original_np).astype(np.uint8)
    return Image.fromarray(overlay)

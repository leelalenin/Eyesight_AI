"""
EYESIGHT AI — src/explainability/gradcam.py
=============================================
Grad-CAM implementation for CNN-based backbones.

Functions:
  _find_last_conv_layer — Auto-detect last Conv2D layer name
  grad_cam              — Produce Grad-CAM heatmap for a given image
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

from src.explainability.utils import preprocess_image, _apply_colormap_overlay, IMG_SIZE
from src.explainability.saliency import _gradient_saliency


def _find_last_conv_layer(model: keras.Model) -> str | None:
    """
    Find the name of the last Conv2D or DepthwiseConv2D layer in the model
    (including inner sub-models). Returns None if no conv layer found.
    """
    last_conv = None
    for layer in model.layers:
        if isinstance(layer, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)):
            last_conv = layer.name
        # Also search inside backbone sub-model
        if hasattr(layer, "layers"):
            for sub in layer.layers:
                if isinstance(sub, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)):
                    last_conv = sub.name   # keep updating to get the last one
    return last_conv


def grad_cam(
    model: keras.Model,
    pil_image: Image.Image,
    layer_name: str | None = None,
) -> Image.Image:
    """
    Grad-CAM heatmap visualization.

    Computes the gradient of the top predicted class score with respect to
    the feature maps of `layer_name` (or the last Conv2D found if None).

    Works best with CNN-based backbones. Falls back to gradient saliency
    if no convolutional layer is present (pure ViT).

    Args:
        model      : Loaded Keras model.
        pil_image  : Input PIL image.
        layer_name : Target layer name (optional; auto-detected if None).

    Returns:
        PIL.Image with Grad-CAM heatmap overlaid.
    """
    if layer_name is None:
        layer_name = _find_last_conv_layer(model)

    if layer_name is None:
        # No conv layer — use gradient saliency instead
        print("[Grad-CAM] No Conv2D found. Using gradient saliency (ViT mode).")
        return _gradient_saliency(model, pil_image)

    # Locate the target layer (may be in the backbone sub-model)
    target_layer = None
    for layer in model.layers:
        if layer.name == layer_name:
            target_layer = layer
            break
        if hasattr(layer, "layers"):
            for sub in layer.layers:
                if sub.name == layer_name:
                    target_layer = sub
                    break

    if target_layer is None:
        print(f"[Grad-CAM] Layer '{layer_name}' not found. Falling back.")
        return _gradient_saliency(model, pil_image)

    # ---------------------------------------------------------------------- #
    #  Build a sub-model: input → target_layer output                        #
    # ---------------------------------------------------------------------- #
    # We need to find which model contains the target layer
    for layer in model.layers:
        if hasattr(layer, "layers"):
            if any(sl.name == layer_name for sl in layer.layers):
                backbone_model = layer
                break
    else:
        backbone_model = model

    # Create feature extractor model
    try:
        feat_model = keras.Model(
            inputs  = backbone_model.input,
            outputs = [target_layer.output, backbone_model.output]
        )
    except Exception:
        return _gradient_saliency(model, pil_image)

    input_tensor = preprocess_image(pil_image)
    original_np  = np.array(pil_image.convert("RGB").resize(IMG_SIZE))

    with tf.GradientTape() as tape:
        conv_output, preds = feat_model(input_tensor, training=False)
        tape.watch(conv_output)
        top_idx = tf.argmax(preds[0])
        score   = preds[:, top_idx]

    # Gradients of class score w.r.t. feature maps
    grads     = tape.gradient(score, conv_output)[0]   # (H', W', C)
    conv_vals = conv_output[0]                          # (H', W', C)

    # Weight each channel by its global average gradient
    weights  = tf.reduce_mean(grads, axis=(0, 1))      # (C,)
    cam      = tf.reduce_sum(weights * conv_vals, axis=-1).numpy()  # (H', W')

    # ReLU → normalize
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    return _apply_colormap_overlay(original_np, cam)

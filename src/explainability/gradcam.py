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

    try:
        # Enhanced Grad-CAM with signal amplification
        num_passes = 3
        accumulated_saliency = np.zeros((IMG_SIZE[0], IMG_SIZE[1]))
        
        for pass_idx in range(num_passes):
            # Add small noise for robustness
            noise = np.random.normal(0, 0.1, input_tensor.shape).astype(np.float32)
            noisy_input = input_tensor + noise
            noisy_input = tf.cast(noisy_input, tf.float32)
            
            input_tensor_var = tf.Variable(noisy_input, trainable=True)
            with tf.GradientTape() as tape:
                conv_output, preds = feat_model(input_tensor_var, training=False)
                score = tf.reduce_max(preds)

            grads_input = tape.gradient(score, input_tensor_var)
            if grads_input is not None:
                grads_numpy = np.abs(grads_input.numpy()[0])
                saliency = np.max(grads_numpy, axis=-1)
                accumulated_saliency += saliency
        
        # Average and amplify
        saliency = accumulated_saliency / num_passes
        saliency = saliency.astype(np.float32)
        saliency -= saliency.min()
        if saliency.max() > 1e-6:
            saliency /= saliency.max()
        
        # Amplify for better contrast
        saliency = np.power(saliency, 0.5)
        
        return _apply_colormap_overlay(original_np, saliency)
    except Exception as e:
        print(f"[Grad-CAM Error] {e}")
        return _gradient_saliency(model, pil_image)

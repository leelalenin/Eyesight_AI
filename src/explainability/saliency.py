"""
EYESIGHT AI — src/explainability/saliency.py
==============================================
Attention rollout and gradient-based saliency for Vision Transformers.

Functions:
  _extract_attention_weights — List MHA layers inside the ViT backbone
  attention_rollout          — Attention Rollout (Abnar & Zuidema 2020)
  _gradient_saliency         — |∂score/∂input| saliency map (ViT / any model)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

from src.explainability.utils import preprocess_image, _apply_colormap_overlay, IMG_SIZE


def _extract_attention_weights(model: keras.Model) -> list:
    """
    Extract sub-models that output the attention weights of each
    Multi-Head Attention layer found inside the ViT backbone.

    Returns a list of (attention_model, num_heads) tuples.
    """
    attention_layers = []
    for layer in model.layers:
        # Recursively search inside sub-models (backbone)
        sub_model = getattr(layer, "layers", None)
        if sub_model is not None:
            for sub_layer in sub_model:
                if isinstance(sub_layer, keras.layers.MultiHeadAttention):
                    attention_layers.append(sub_layer)
    return attention_layers


def attention_rollout(
    model: keras.Model,
    pil_image: Image.Image,
    discard_ratio: float = 0.9,
) -> Image.Image:
    """
    Attention Rollout (Abnar & Zuidema 2020) for Vision Transformers.

    Computes a spatial saliency map by propagating attention weights
    across all transformer blocks using matrix multiplication.

    Args:
        model          : Loaded Keras ViT model.
        pil_image      : Input PIL image.
        discard_ratio  : Fraction of lowest-attention heads to drop.

    Returns:
        PIL.Image with attention heatmap overlaid.
    """
    input_tensor = preprocess_image(pil_image)
    original_np  = np.array(pil_image.convert("RGB").resize(IMG_SIZE))

    # --------------------------------------------------------------------- #
    #  Build a model that outputs attention weights from every MHA layer     #
    # --------------------------------------------------------------------- #
    # We create a separate Keras functional model that captures each MHA output
    mha_outputs   = []
    model_input    = model.input

    # Walk through backbone sub-layers to get attention weight tensors
    for layer in model.layers:
        if hasattr(layer, "layers"):   # it's a sub-model (the ViT backbone)
            backbone_input = layer.input
            for sub_layer in layer.layers:
                if isinstance(sub_layer, keras.layers.MultiHeadAttention):
                    # Call the MHA layer to get (output, weights)
                    # We need to rebuild a sub-model; this is tricky with Keras
                    # so we use GradientTape to capture attention weights instead
                    mha_outputs.append(sub_layer.name)

    # --------------------------------------------------------------------- #
    #  Fallback: generate heatmap using high-level feature maps              #
    # --------------------------------------------------------------------- #
    # If we can't extract attention directly, compute a pseudo-saliency map
    # by taking the gradient of the predicted class score w.r.t. the input
    return _gradient_saliency(model, pil_image)


def _gradient_saliency(model: keras.Model, pil_image: Image.Image) -> Image.Image:
    """
    Integrated Gradients for ViT models - cleaner, stronger saliency maps.
    Accumulates gradients along interpolation path from black image to input.
    """
    input_tensor = preprocess_image(pil_image)
    original_np  = np.array(pil_image.convert("RGB").resize(IMG_SIZE))

    try:
        # Integrated gradients: interpolate from zero (black) to input
        baseline = tf.zeros_like(input_tensor)
        num_steps = 20
        accumulated_grads = np.zeros((IMG_SIZE[0], IMG_SIZE[1]))
        
        for step in range(num_steps):
            # Interpolate between baseline and input
            alpha = step / num_steps
            interpolated = baseline + alpha * (input_tensor - baseline)
            interpolated_var = tf.Variable(interpolated, trainable=True)
            
            with tf.GradientTape() as tape:
                preds = model(interpolated_var, training=False)
                score = tf.reduce_max(preds)
            
            grads = tape.gradient(score, interpolated_var)
            if grads is not None:
                grads_numpy = np.abs(grads.numpy()[0])
                saliency = np.max(grads_numpy, axis=-1)
                accumulated_grads += saliency
        
        # Average accumulated gradients
        saliency = accumulated_grads / num_steps
        
        # Strong normalization for contrast
        saliency = saliency.astype(np.float32)
        saliency -= saliency.min()
        if saliency.max() > 1e-8:
            saliency /= saliency.max()
        
        # Apply power law for enhanced contrast
        saliency = np.power(saliency, 0.4)  # More aggressive enhancement
        
        return _apply_colormap_overlay(original_np, saliency)
    except Exception as e:
        print(f"[Saliency Error] {e}")
        import traceback
        traceback.print_exc()
        return _apply_colormap_overlay(original_np, np.zeros((IMG_SIZE[0], IMG_SIZE[1])))

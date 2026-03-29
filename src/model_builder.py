"""
EYESIGHT AI — src/model_builder.py
=====================================
ViT-B16 classification model construction with transfer learning.

Functions:
  build_vit_model — Build backbone + classification head, return (model, backbone)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import IMAGE_SIZE, NUM_CLASSES


def build_vit_model(num_classes: int, available_classes: list):
    """
    Build a classification head on top of ViT-B16 pretrained backbone.

    Strategy:
      - Try to load ViT-B16 from `vit-keras` library (ImageNet-21k weights)
      - Fall back to EfficientNetV2B0 if vit-keras is not installed
        (allows the script to run without the optional vit-keras wheel)

    The backbone is initially frozen; fine-tuning is done in a second phase.
    """
    try:
        import vit
        print("[Model] Loading ViT-B16 pretrained backbone (vit-keras)...")
        backbone = vit.vit_b16(
            image_size      = IMAGE_SIZE[0],
            activation      = "softmax",
            pretrained      = True,
            include_top     = False,
            pretrained_top  = False,
        )
        backbone_name = "vit_b16"
    except ImportError:
        print(
            "[Model] vit-keras not found — falling back to EfficientNetV2B0.\n"
            "        Install with: pip install vit-keras"
        )
        backbone = keras.applications.EfficientNetV2B0(
            include_top = False,
            weights     = "imagenet",
            input_shape = (*IMAGE_SIZE, 3),
            pooling     = None,
        )
        backbone_name = "efficientnetv2b0"

    # ------------------------------------------------------------------ #
    #  Freeze backbone for warm-up phase                                  #
    # ------------------------------------------------------------------ #
    backbone.trainable = False
    print(f"[Model] Backbone: {backbone_name}  |  Params: {backbone.count_params():,}")

    # ------------------------------------------------------------------ #
    #  Classification head                                                #
    # ------------------------------------------------------------------ #
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="retinal_image")
    x = backbone(inputs, training=False)

    # Global pooling (works for both ViT and CNN backbones)
    if len(x.shape) == 3:
        # ViT output: (batch, seq_len, hidden_dim) — use mean pooling
        x = layers.GlobalAveragePooling1D(name="gap1d")(x)
    else:
        # CNN output: (batch, H, W, C)
        x = layers.GlobalAveragePooling2D(name="gap2d")(x)

    x = layers.Dense(512, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Dropout(0.4, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="fc2")(x)
    x = layers.Dropout(0.3, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="EyesightAI")
    model.summary()
    return model, backbone

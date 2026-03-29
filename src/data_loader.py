"""
EYESIGHT AI — src/data_loader.py
==================================
Dataset loading and preprocessing pipeline.

Functions:
  _normalize     — Normalize pixel values to [0, 1]
  _augment       — Training-time data augmentation
  load_datasets  — Load, split, and pipeline the dataset
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.config import DATASET_DIR, IMAGE_SIZE, BATCH_SIZE, SEED


def _normalize(image, label):
    """Normalize pixel values to [0, 1]."""
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def _augment(image, label):
    """
    Light augmentation applied only during training:
      random flip, rotation, brightness/contrast jitter.
    """
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def load_datasets():
    """
    Load images from DATASET_DIR using Keras ImageDataset utility.
    Returns (train_ds, val_ds, test_ds, class_names).

    The directory is first loaded as a full dataset, then split 70/15/15.
    """
    print(f"\n[Data] Loading images from: {DATASET_DIR}")
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}\n"
            "Please download the dataset and place it inside 'dataset/' folder.\n"
            "See README.md for dataset download instructions."
        )

    # Discover available classes automatically from subfolder names
    available_classes = sorted([
        d.name for d in DATASET_DIR.iterdir() if d.is_dir()
    ])
    if not available_classes:
        raise RuntimeError(
            "No class subdirectories found in dataset/. "
            "Ensure the folder structure is: dataset/<ClassName>/<images>"
        )
    print(f"[Data] Found classes: {available_classes}")

    # ---------------------------------------------------------------------- #
    #  Load full dataset (no split yet)                                       #
    # ---------------------------------------------------------------------- #
    full_ds = keras.utils.image_dataset_from_directory(
        directory      = str(DATASET_DIR),
        labels         = "inferred",
        label_mode     = "categorical",
        class_names    = available_classes,
        color_mode     = "rgb",
        image_size     = IMAGE_SIZE,
        batch_size     = None,         # no batching yet — need indices for split
        shuffle        = True,
        seed           = SEED,
    )

    # Collect all samples into a list for splitting
    images, labels = [], []
    print("[Data] Scanning dataset (this may take a moment)...")
    for img, lbl in full_ds:
        images.append(img.numpy())
        labels.append(lbl.numpy())

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=np.float32)

    # Convert one-hot → integer for stratified split
    label_ints = np.argmax(labels, axis=1)
    print("Class distribution:", np.bincount(label_ints))

    # ---------------------------------------------------------------------- #
    #  Stratified 70 / 15 / 15 split                                         #
    # ---------------------------------------------------------------------- #
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.30, stratify=label_ints, random_state=SEED
    )
    label_ints_temp = np.argmax(y_temp, axis=1)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=label_ints_temp, random_state=SEED
    )

    print(
        f"[Data] Split → Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}"
    )

    # ---------------------------------------------------------------------- #
    #  Build tf.data pipelines                                                #
    # ---------------------------------------------------------------------- #
    def make_pipeline(X, y, augment=False):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
        ds = ds.map(_normalize, num_parallel_calls=tf.data.AUTOTUNE)
        if augment:
            ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = make_pipeline(X_train, y_train, augment=True)
    val_ds   = make_pipeline(X_val,   y_val,   augment=False)
    test_ds  = make_pipeline(X_test,  y_test,  augment=False)

    # Compute class weights to handle imbalanced datasets
    class_weights = compute_class_weight(
        class_weight = "balanced",
        classes      = np.unique(label_ints),
        y            = label_ints,
    )
    class_weight_dict = dict(enumerate(class_weights))
    class_weight_dict[2] *= 1.5   # boost glaucoma
    print(f"[Data] Class weights: {class_weight_dict}")

    return train_ds, val_ds, test_ds, available_classes, class_weight_dict, y_test

"""
EYESIGHT AI — training_script.py  (Entry Point)
=================================================
Vision Transformer (ViT-B16) fine-tuned for retinal disease classification.

Classes:
  0 — Normal
  1 — Diabetic Retinopathy
  2 — Glaucoma
  3 — Cataract
  4 — Age-related Macular Degeneration (AMD)

Dataset layout expected inside  `dataset/` folder:
  dataset/
    Normal/
    Diabetic_Retinopathy/
    Glaucoma/
    Cataract/
    AMD/

Compatible with: Google Colab | Local machine (GPU recommended)

Run:
    python training_script.py
"""

import tensorflow as tf

# src modules — each responsible for a single concern
from src.config import (
    MODEL_PATH, NUM_CLASSES,
    EPOCHS_WARMUP, EPOCHS_FINETUNE,
    LEARNING_RATE_WARMUP, LEARNING_RATE_FINETUNE,
)
from src.data_loader   import load_datasets
from src.model_builder import build_vit_model
from src.trainer       import compile_model, get_callbacks
from src.evaluator     import save_training_plots, evaluate_model


def train():
    print("=" * 60)
    print("  EYESIGHT AI — Vision Transformer Retinal Disease Detector")
    print("=" * 60)

    # GPU check
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[GPU] Using {len(gpus)} GPU(s)")
    else:
        print("[GPU] No GPU detected — running on CPU (training will be slow)")

    # ------------------------------------------------------------------ #
    #  1. Load data                                                       #
    # ------------------------------------------------------------------ #
    train_ds, val_ds, test_ds, avail_classes, class_weights, y_test = load_datasets()

    # ------------------------------------------------------------------ #
    #  2. Build model                                                     #
    # ------------------------------------------------------------------ #
    model, backbone = build_vit_model(NUM_CLASSES, avail_classes)

    # ------------------------------------------------------------------ #
    #  3. Phase 1 — Warm-up with frozen backbone                         #
    # ------------------------------------------------------------------ #
    print(f"\n[Train] Phase 1: Warm-up ({EPOCHS_WARMUP} epochs, backbone frozen)")
    compile_model(model, LEARNING_RATE_WARMUP)
    history_warmup = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = EPOCHS_WARMUP,
        callbacks       = get_callbacks("warmup"),
        class_weight    = class_weights,
        verbose         = 1,
    )

    # ------------------------------------------------------------------ #
    #  4. Phase 2 — Fine-tune by unfreezing top transformer blocks        #
    # ------------------------------------------------------------------ #
    print(f"\n[Train] Phase 2: Fine-tuning ({EPOCHS_FINETUNE} epochs, partial unfreeze)")
    backbone.trainable = True

    # Unfreeze only the last 4 layers of the backbone
    total_layers = len(backbone.layers)
    for layer in backbone.layers[: total_layers - 4]:
        layer.trainable = False

    trainable_count = sum(1 for l in backbone.layers if l.trainable)
    print(f"[Train] Trainable backbone layers: {trainable_count} / {total_layers}")

    compile_model(model, LEARNING_RATE_FINETUNE)
    history_finetune = model.fit(
        train_ds,
        validation_data = val_ds,
        epochs          = EPOCHS_FINETUNE,
        callbacks       = get_callbacks("finetune"),
        class_weight    = class_weights,
        verbose         = 1,
    )

    # ------------------------------------------------------------------ #
    #  5. Save final model                                                #
    # ------------------------------------------------------------------ #
    model.save(str(MODEL_PATH))
    print(f"\n[Model] Saved to {MODEL_PATH}")

    # ------------------------------------------------------------------ #
    #  6. Save plots and evaluate                                         #
    # ------------------------------------------------------------------ #
    save_training_plots(history_warmup, history_finetune)
    evaluate_model(model, test_ds, avail_classes)

    print("\n[Done] Training complete! Run 'streamlit run app.py' to launch the web app.")


if __name__ == "__main__":
    train()

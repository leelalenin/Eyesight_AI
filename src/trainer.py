"""
EYESIGHT AI — src/trainer.py
==============================
Training helpers: model compilation and Keras callbacks.

Functions:
  compile_model  — Compile model with Adam + CategoricalCrossentropy
  get_callbacks  — Return list of Keras callbacks for a training phase
"""

from tensorflow import keras

from src.config import MODEL_DIR, METRICS_DIR


def compile_model(model, learning_rate):
    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate),
        # loss      = keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        loss = keras.losses.CategoricalCrossentropy(),
        metrics   = ["accuracy", keras.metrics.AUC(name="auc")],
    )


def get_callbacks(phase: str):
    """Create Keras callbacks for checkpointing and early stopping."""
    checkpoint_path = str(MODEL_DIR / f"checkpoint_{phase}.keras")
    return [
        keras.callbacks.ModelCheckpoint(
            filepath          = checkpoint_path,
            monitor           = "val_loss",
            save_best_only    = True,
            save_weights_only = False,
            verbose           = 1,
        ),
        keras.callbacks.EarlyStopping(
            monitor              = "val_loss",
            patience             = 8,
            restore_best_weights = True,
            verbose              = 1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor  = "val_loss",
            factor   = 0.5,
            patience = 3,
            min_lr   = 1e-7,
            verbose  = 1,
        ),
        keras.callbacks.CSVLogger(
            str(METRICS_DIR / f"log_{phase}.csv"), append=True
        ),
    ]

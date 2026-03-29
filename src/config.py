"""
EYESIGHT AI — src/config.py
=============================
Central configuration: paths, hyperparameters, and class definitions.
Imported by all other modules so that settings live in one place.
"""

import os
import warnings
from pathlib import Path

# --------------------------------------------------------------------------- #
#  Suppress minor TF / NumPy deprecation noise                                #
# --------------------------------------------------------------------------- #
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# =========================================================================== #
#  PATHS                                                                       #
# =========================================================================== #
# BASE_DIR points to the project root (EYESIGHT_AI/), one level above src/
BASE_DIR      = Path(__file__).parent.parent.resolve()
DATASET_DIR   = BASE_DIR / "dataset"
MODEL_DIR     = BASE_DIR / "model"
METRICS_DIR   = MODEL_DIR / "metrics"
MODEL_PATH    = MODEL_DIR / "vit_model.keras"
HISTORY_PATH  = METRICS_DIR / "training_history.csv"

# =========================================================================== #
#  HYPERPARAMETERS                                                             #
# =========================================================================== #
IMAGE_SIZE    = (224, 224)        # ViT-B16 native input size
BATCH_SIZE    = 16
EPOCHS_WARMUP = 10                # frozen backbone warm-up
EPOCHS_FINETUNE = 30             # partial unfreeze fine-tuning
LEARNING_RATE_WARMUP   = 1e-3
LEARNING_RATE_FINETUNE = 1e-5
SEED          = 42

# =========================================================================== #
#  CLASS DEFINITIONS                                                           #
# =========================================================================== #

# Training class names — must match dataset subfolder names exactly
CLASS_NAMES = [
    "normal",
    "diabetic_retinopathy",
    "glaucoma",
    "cataract",
]
NUM_CLASSES = len(CLASS_NAMES)

# =========================================================================== #
#  DIRECTORY SETUP                                                             #
# =========================================================================== #
# Create output directories if they don't exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

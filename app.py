"""
EYESIGHT AI — app.py  (Entry Point)
======================================
Vision Transformer-Based Retinal Disease Detection

Pages:
  • 🔬 Diagnosis   — Upload image → Prediction + Grad-CAM heatmap
  • 📊 Model Metrics — Confusion matrix, accuracy/loss training curves
  • ℹ️ About       — Architecture, dataset, tech stack

Run:
    streamlit run app.py
"""

import os
import io
import sys
import numpy as np
import streamlit as st
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# =========================================================================== #
#  Page Config — MUST be first Streamlit call                                 #
# =========================================================================== #
st.set_page_config(
    page_title = "EYESIGHT AI",
    page_icon  = "👁️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# =========================================================================== #
#  Paths                                                                       #
# =========================================================================== #
BASE_DIR    = Path(__file__).parent.resolve()
MODEL_PATH  = BASE_DIR / "model" / "vit_model.keras"
METRICS_DIR = BASE_DIR / "model" / "metrics"

# =========================================================================== #
#  src imports — all logic lives in submodules                                 #
# =========================================================================== #
from src.app.styles              import inject_css
from src.app.sidebar             import render_sidebar
from src.app.pages.diagnosis     import page_diagnosis
from src.app.pages.metrics       import page_metrics
from src.app.pages.about         import page_about

# Inject custom CSS immediately after page config
inject_css()


# =========================================================================== #
#  Model Loading (Cached)                                                      #
# =========================================================================== #

@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained Keras model. Returns (model, error_message)."""
    if not MODEL_PATH.exists():
        return None, f"Model file not found: {MODEL_PATH}"
    try:
        import tensorflow as tf
        from tensorflow import keras
        model = keras.models.load_model(str(MODEL_PATH), compile=False)
        return model, None
    except Exception as e:
        return None, str(e)


# =========================================================================== #
#  MAIN                                                                        #
# =========================================================================== #

def main():
    # Load model
    with st.spinner("Loading AI model..."):
        model, error = load_model()

    is_demo = model is None

    # Sidebar navigation
    page = render_sidebar(not is_demo)

    # Route to page
    if page == "Diagnosis":
        page_diagnosis(model, is_demo)
    elif page == "Model Metrics":
        page_metrics()
    elif page == "About":
        page_about()


if __name__ == "__main__":
    main()

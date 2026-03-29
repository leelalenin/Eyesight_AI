"""
EYESIGHT AI — src/app/sidebar.py
===================================
Sidebar navigation and model status widget.

Functions:
  render_sidebar — Render sidebar, return selected page name (no emoji)
"""

import streamlit as st


def render_sidebar(model_loaded: bool) -> str:
    """
    Render the app sidebar with navigation and model status.

    Args:
        model_loaded: True if a trained model was successfully loaded.

    Returns:
        Selected page name with emoji stripped (e.g. "Diagnosis").
    """
    with st.sidebar:
        st.markdown("## 👁️ EYESIGHT AI")
        st.markdown("---")

        # Navigation
        page = st.radio(
            "Navigation",
            ["🔬 Diagnosis", "📊 Model Metrics", "ℹ️ About"],
            label_visibility="collapsed",
        )

        st.markdown("---")

        # Model status
        if model_loaded:
            st.markdown("**Model Status**")
            st.success("✅ Model loaded")
        else:
            st.markdown("**Model Status**")
            st.warning("⚠️ Demo mode active")
            st.caption("Train the model first. See README.md.")

        st.markdown("---")
        st.markdown(
            '<div class="sidebar-info">'
            '<b>Detectable Conditions</b><br><br>'
            '✅ Normal<br>'
            '⚠️ Diabetic Retinopathy<br>'
            '🔴 Glaucoma<br>'
            '🔵 Cataract<br>'
            '🟣 AMD<br>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.caption("⚕️ For research use only. Not a substitute for clinical diagnosis.")

    return page.split(" ", 1)[1]   # strip emoji

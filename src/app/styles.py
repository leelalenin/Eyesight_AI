"""
EYESIGHT AI — src/app/styles.py
=================================
Custom CSS injected into the Streamlit app.
Call inject_css() once at app startup.
"""

import streamlit as st


APP_CSS = """
<style>
/* Import Google Font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
    color: white;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.hero-header h1 {
    font-size: 2.8rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-header p {
    font-size: 1.05rem;
    color: #a0c4d8;
    margin: 0.4rem 0 0;
}

/* Result card */
.result-card {
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    border-left: 6px solid;
    background: rgba(255,255,255,0.05);
}

/* Demo mode banner */
.demo-banner {
    background: linear-gradient(90deg, #1a1a2e, #16213e);
    border: 1px solid #f39c12;
    border-radius: 10px;
    padding: 1rem 1.5rem;
    color: #f39c12;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}

/* Metric card */
.metric-card {
    background: linear-gradient(135deg, #1e3c72, #2a5298);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    color: white;
}

/* Confidence bar label */
.conf-label {
    font-size: 0.85rem;
    color: #aaa;
    margin-bottom: 0.2rem;
}

/* Section divider */
.section-divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.1);
    margin: 1.5rem 0;
}

/* Sidebar styling */
.sidebar-info {
    background: rgba(255,255,255,0.05);
    border-radius: 10px;
    padding: 1rem;
    font-size: 0.85rem;
}
</style>
"""


def inject_css():
    """Inject the app's custom CSS into the Streamlit page."""
    st.markdown(APP_CSS, unsafe_allow_html=True)

"""
EYESIGHT AI — src/app/pages/diagnosis.py
==========================================
Diagnosis page: image upload, model inference, result card, Grad-CAM heatmap.

Functions:
  page_diagnosis    — Main diagnosis page renderer
  _show_sample_info — Card grid showing detectable conditions (shown before upload)
"""

import streamlit as st
from PIL import Image

from src.app.inference import (
    CLASS_NAMES, run_inference, get_heatmap, demo_predict, demo_heatmap
)

CLASS_DESCRIPTIONS = {
    "Normal"                    : "No signs of retinal disease detected. The eye appears healthy.",
    "Diabetic Retinopathy"      : "Damage to blood vessels in the retina caused by diabetes. Early detection prevents vision loss.",
    "Glaucoma"                  : "Optic nerve damage often caused by increased eye pressure. A leading cause of blindness.",
    "Cataract"                  : "Clouding of the eye's natural lens. Treatable with surgery.",
    "AMD (Macular Degeneration)": "Age-related degeneration of the macula affecting central vision.",
}

CLASS_COLORS = {
    "Normal"                    : "#4CAF50",
    "Diabetic Retinopathy"      : "#F44336",
    "Glaucoma"                  : "#FF9800",
    "Cataract"                  : "#2196F3",
    "AMD (Macular Degeneration)": "#9C27B0",
}

CLASS_ICONS = {
    "Normal"                    : "✅",
    "Diabetic Retinopathy"      : "⚠️",
    "Glaucoma"                  : "🔴",
    "Cataract"                  : "🔵",
    "AMD (Macular Degeneration)": "🟣",
}


def page_diagnosis(model, is_demo: bool):
    # Hero header
    st.markdown("""
    <div class="hero-header">
        <h1>👁️ EYESIGHT AI</h1>
        <p>Vision Transformer · Retinal Disease Detection · Powered by Deep Learning</p>
    </div>
    """, unsafe_allow_html=True)

    if is_demo:
        st.markdown("""
        <div class="demo-banner">
            ⚠️ <b>Demo Mode</b> — No trained model found.
            Predictions below are illustrative only.
            Run <code>python training_script.py</code> then restart this app.
        </div>
        """, unsafe_allow_html=True)

    # ------------------------------------------------------------------ #
    #  Upload section                                                     #
    # ------------------------------------------------------------------ #
    st.markdown("### 📤 Upload Retinal Fundus Image")
    uploaded_file = st.file_uploader(
        label       = "Drag & drop or click to browse",
        type        = ["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        label_visibility = "collapsed",
    )

    if uploaded_file is None:
        st.info("👆 Upload a retinal fundus image to begin analysis.")
        _show_sample_info()
        return

    pil_image = Image.open(uploaded_file)

    col_img, col_result = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown("**Uploaded Image**")
        st.image(pil_image, use_container_width=True, caption=uploaded_file.name)
        st.caption(f"Size: {pil_image.size[0]} × {pil_image.size[1]} px  |  Mode: {pil_image.mode}")

    with col_result:
        analyze_btn = st.button(
            "🔬 Analyze Image",
            type="primary",
            use_container_width=True,
        )

        if not analyze_btn:
            st.markdown("Click **Analyze Image** to run the AI diagnosis.")
            return

    # ------------------------------------------------------------------ #
    #  Run analysis                                                       #
    # ------------------------------------------------------------------ #
    with st.spinner("Analyzing retinal image..."):
        if is_demo:
            pred = demo_predict(pil_image)
        else:
            pred = run_inference(model, pil_image)

    class_name  = pred["class"]
    confidence  = pred["confidence"]
    color       = CLASS_COLORS.get(class_name, "#607D8B")
    icon        = CLASS_ICONS.get(class_name, "🔵")
    description = CLASS_DESCRIPTIONS.get(class_name, "")

    with col_result:
        st.markdown(f"""
            <div class="result-card" style="border-color:{color}; border-left-width:6px; 
                 background:linear-gradient(135deg,{color}18,{color}05);">
                <h2 style="color:{color}; margin:0;">{icon} {class_name}</h2>
                <p style="color:#aaa; margin:0.3rem 0 0.8rem;">{description}</p>
                <h3 style="margin:0;">Confidence: <span style="color:{color};">{confidence:.1%}</span></h3>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown("**Confidence Scores — All Classes**")

        # Confidence bars
        scores = pred["scores"]
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        for cls, score in sorted_scores:
            bar_color = CLASS_COLORS.get(cls, "#607D8B")
            st.markdown(f"<div class='conf-label'>{CLASS_ICONS.get(cls,'')} {cls}</div>", unsafe_allow_html=True)
            st.progress(score, text=f"{score:.1%}")

    # ------------------------------------------------------------------ #
    #  Grad-CAM heatmap                                                   #
    # ------------------------------------------------------------------ #
    st.markdown("---")
    st.markdown("### 🔥 Explainability Heatmap (Grad-CAM Visualization)")
    st.caption(
        "The heatmap highlights regions the model focused on to make its prediction. "
        "Warm (red/yellow) areas have the highest influence on the diagnosis."
    )

    with st.spinner("Generating heatmap..."):
        if is_demo:
            heatmap_img = demo_heatmap(pil_image)
            method_used = "Demo (Radial Gradient)"
        else:
            heatmap_img, method_used = get_heatmap(model, pil_image)

    hcol1, hcol2 = st.columns(2, gap="medium")
    with hcol1:
        st.image(pil_image.convert("RGB").resize((224, 224)), caption="Original Image", use_container_width=True)
    with hcol2:
        if heatmap_img is not None:
            st.image(heatmap_img, caption=f"Heatmap Overlay ({method_used})", use_container_width=True)
        else:
            st.info("Heatmap unavailable.")

    # ------------------------------------------------------------------ #
    #  Disclaimer                                                         #
    # ------------------------------------------------------------------ #
    st.markdown("---")
    st.markdown(
        "> ⚠️ **Medical Disclaimer**: This tool is for research and educational purposes only. "
        "It does not constitute medical advice. Always consult a qualified ophthalmologist for diagnosis."
    )


def _show_sample_info():
    st.markdown("---")
    st.markdown("#### 💡 What this app detects")
    cols = st.columns(5)
    for i, (name, icon) in enumerate(CLASS_ICONS.items()):
        with cols[i]:
            color = CLASS_COLORS[name]
            st.markdown(
                f"<div style='background:{color}22; border:1px solid {color}; border-radius:10px;"
                f"padding:0.8rem; text-align:center;'>"
                f"<div style='font-size:2rem;'>{icon}</div>"
                f"<div style='font-size:0.8rem; color:{color}; font-weight:600;'>{name}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

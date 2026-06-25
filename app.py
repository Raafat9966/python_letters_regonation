"""
app.py
------
Streamlit app for handwritten English letter recognition (A-Z).

Usage:
    streamlit run app.py

The user can either draw a letter on the canvas or upload an image.
The CNN model predicts the letter and shows the top-3 predictions
with confidence percentages.
"""

import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

from preprocess import preprocess_image, is_blank

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_PATH = "letter_model.keras"
LABELS = [chr(ord("A") + i) for i in range(26)]  # ['A', 'B', …, 'Z']

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Handwritten Letter Recognizer", layout="centered")

# ── Load model (cached so it only loads once) ──────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file '{MODEL_PATH}' not found.\n\n"
            "Please train the model first:\n```\npython train_model.py\n```"
        )
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()


# ── Prediction helper ──────────────────────────────────────────────────────────
def _tta_probabilities(img_2d: np.ndarray) -> np.ndarray:
    """Average softmax over slight rotations (test-time augmentation)."""
    import cv2 as _cv2
    h, w = img_2d.shape
    cx, cy = w / 2, h / 2
    angles = [0, -15, -10, -5, 5, 10, 15]
    probs = np.zeros(len(LABELS), dtype="float32")
    for angle in angles:
        M = _cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated = _cv2.warpAffine(img_2d, M, (w, h))
        batch = rotated.reshape(1, 28, 28, 1)
        probs += model.predict(batch, verbose=0)[0]
    return probs / len(angles)


def predict(pil_image: Image.Image):
    """
    Run the model on a PIL image.
    Returns (predicted_letter, top3_letters, top3_confidences, preprocessed_pil).
    """
    img_array = preprocess_image(pil_image)
    probabilities = _tta_probabilities(img_array[0, :, :, 0])

    # Top-3 predictions
    top3_indices = np.argsort(probabilities)[::-1][:3]
    top3_letters = [LABELS[i] for i in top3_indices]
    top3_confs = [float(probabilities[i]) * 100 for i in top3_indices]

    # Convert preprocessed array back to a PIL image for the debug preview
    preview = Image.fromarray((img_array[0, :, :, 0] * 255).astype("uint8"))
    return top3_letters[0], top3_letters, top3_confs, preview


# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("✏️ Handwritten Letter Recognizer")
st.caption("Draw a letter (A-Z) or upload an image to get a prediction.")

tab_draw, tab_upload = st.tabs(["✏️ Draw", "📁 Upload"])

# ── Tab 1: Draw ────────────────────────────────────────────────────────────────
with tab_draw:
    st.markdown("Draw a single **capital letter** in the box below.")

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",  # transparent fill
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
        display_toolbar=True,
    )

    col_predict, col_clear = st.columns([1, 1])
    with col_predict:
        predict_btn = st.button("🔍 Predict", use_container_width=True, key="predict_draw")

    if predict_btn:
        if canvas_result.image_data is not None:
            # canvas returns an RGBA numpy array
            pil_img = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA")

            if is_blank(pil_img):
                st.warning("The canvas looks empty. Please draw a letter first.")
            else:
                with st.spinner("Predicting …"):
                    letter, top3_l, top3_c, debug_img = predict(pil_img)

                st.success(f"### Predicted letter: **{letter}**")

                st.markdown("**Top 3 predictions:**")
                for ltr, conf in zip(top3_l, top3_c):
                    st.progress(int(conf), text=f"{ltr}  —  {conf:.1f}%")

                with st.expander("What the model sees (28×28)"):
                    st.image(debug_img.resize((140, 140), Image.Resampling.NEAREST),
                             caption="Preprocessed input", clamp=True)
        else:
            st.warning("Please draw a letter first.")


# ── Tab 2: Upload ──────────────────────────────────────────────────────────────
with tab_upload:
    st.markdown("Upload a **PNG, JPG, or JPEG** image of a handwritten letter.")

    uploaded_file = st.file_uploader(
        "Choose an image …",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file)

        # Show a small preview
        preview = pil_img.copy()
        preview.thumbnail((200, 200))
        st.image(preview, caption="Uploaded image", use_container_width=False)

        if is_blank(pil_img):
            st.warning("The image appears to be blank or has very little content.")
        else:
            with st.spinner("Predicting …"):
                letter, top3_l, top3_c, debug_img = predict(pil_img)

            st.success(f"### Predicted letter: **{letter}**")

            st.markdown("**Top 3 predictions:**")
            for ltr, conf in zip(top3_l, top3_c):
                st.progress(int(conf), text=f"{ltr}  —  {conf:.1f}%")

            with st.expander("What the model sees (28×28)"):
                st.image(debug_img.resize((140, 140), Image.Resampling.NEAREST),
                         caption="Preprocessed input", clamp=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Model: CNN trained on EMNIST Letters dataset · Runs fully offline")

"""
pages/3_Prediction.py
Upload a steel-surface image and classify its defect type, using the saved CNN.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="NEU Steel Defect Prediction",
    page_icon="🔩",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "neu_defect_cnn.keras"
METADATA_PATH = BASE_DIR / "model_metadata.json"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"
SAMPLES_DIR = BASE_DIR / "sample_images"
IMG_SIZE = (64, 64)


# =========================================================
# ARTIFACT LOADING (cached, so it runs once per session)
# =========================================================

@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """Load the trained CNN and its metadata."""
    model = keras.models.load_model(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    return model, metadata


@st.cache_data
def load_table(path: Path):
    """Load an optional CSV report; return None if it does not exist."""
    return pd.read_csv(path) if path.exists() else None


def predict_defect(pil_image: Image.Image, model, classes):
    """Preprocess one image the same way as training, then predict its class."""
    img = pil_image.convert("L").resize(IMG_SIZE)
    arr = np.array(img, dtype="float32")[np.newaxis, ..., np.newaxis] / 255.0
    probs = model.predict(arr, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    return [(classes[i], float(probs[i])) for i in order]


# =========================================================
# LOAD MODEL (fail gracefully if artifacts are missing)
# =========================================================

try:
    model, meta = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Run `03_CNN_Model_Building_Annotated.ipynb` to generate "
        "`neu_defect_cnn.keras` and `model_metadata.json`, then restart the app."
    )
    st.stop()
except Exception as exc:
    st.error(
        f"The saved model could not be loaded ({type(exc).__name__}). "
        "Re-run `03_CNN_Model_Building_Annotated.ipynb` in this environment to regenerate it."
    )
    st.stop()

CLASSES = meta["classes"]


# =========================================================
# HEADER + SIDEBAR MODEL CARD
# =========================================================

st.title("🔩 NEU Steel Surface Defect Prediction")
st.write("Upload a steel-surface patch image, or try one of the sample images, to classify its defect type.")

with st.sidebar:
    st.header("Model")
    st.write(f"**{meta['model_name']}**")
    st.metric("Test accuracy", f"{meta['test_accuracy']:.1%}")
    st.metric("Test loss", f"{meta['test_loss']:.3f}")
    st.caption("Per-class F1 score:")
    st.dataframe(
        pd.DataFrame(meta["per_class_f1"].items(), columns=["Class", "F1"]).round(3),
        hide_index=True,
        use_container_width=True,
    )


# =========================================================
# TABS
# =========================================================

tab_predict, tab_insights = st.tabs(["🔮 Prediction", "📊 Model Insights"])

with tab_predict:
    st.subheader("Choose an image")

    source = st.radio("Image source", ["Upload my own", "Try a sample image"], horizontal=True)

    image = None
    if source == "Upload my own":
        uploaded = st.file_uploader("Upload a steel-surface image", type=["jpg", "jpeg", "png", "bmp"])
        if uploaded is not None:
            image = Image.open(uploaded)
    else:
        if SAMPLES_DIR.exists():
            sample_name = st.selectbox("Sample class", sorted(p.stem for p in SAMPLES_DIR.glob("*.jpg")))
            image = Image.open(SAMPLES_DIR / f"{sample_name}.jpg")
        else:
            st.info("No sample images bundled with this app.")

    if image is not None:
        col_img, col_result = st.columns([1, 1.2])
        col_img.image(image, caption="Input image", use_container_width=True)

        ranked = predict_defect(image, model, CLASSES)
        top_class, top_prob = ranked[0]

        with col_result:
            st.success(f"Predicted defect: **{top_class}**")
            st.metric("Confidence", f"{top_prob:.1%}")
            st.progress(min(max(top_prob, 0.0), 1.0))

            st.caption("Full class probabilities:")
            prob_df = pd.DataFrame(ranked, columns=["Class", "Probability"])
            st.bar_chart(prob_df.set_index("Class"))


with tab_insights:
    leaderboard = load_table(COMPARISON_PATH)
    st.subheader("Model summary")
    if leaderboard is None:
        st.info("`model_comparison.csv` not found. Run `03_CNN_Model_Building_Annotated.ipynb` to generate it.")
    else:
        st.dataframe(leaderboard, hide_index=True, use_container_width=True)

    st.subheader("Per-class F1 score")
    f1_df = pd.DataFrame(meta["per_class_f1"].items(), columns=["Class", "F1"]).sort_values("F1")
    st.bar_chart(f1_df.set_index("Class"))

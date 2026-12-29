"""
Home.py - Introduction page.
Run with:  python -m streamlit run Home.py
"""

import streamlit as st

from utils import load_metadata_table, kpi_row

st.set_page_config(page_title="NEU Steel Defect | Introduction", layout="wide")

st.title("🔩 NEU Steel Surface Defect Detection")
st.markdown(
    "Classify steel-surface images into one of six defect types using a CNN "
    "trained on the NEU-DET dataset."
)

st.markdown(
    """
    | Page | What it covers |
    |---|---|
    | **Home** *(this page)* | Dataset overview |
    | **1. EDA** | Class balance, sample images, pixel intensities |
    | **2. Conclusion** | Key findings and recommendations |
    | **3. Prediction** | Upload a steel-surface image and classify it |
    """
)

df = load_metadata_table()
kpi_row(df)
st.dataframe(df.head(10))

st.caption(
    "Defect classes: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches."
)

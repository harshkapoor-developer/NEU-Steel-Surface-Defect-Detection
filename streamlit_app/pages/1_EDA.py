"""
pages/1_EDA.py
Interactive charts with a class filter.
"""

import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st

from utils import load_metadata_table, kpi_row, load_arrays

st.set_page_config(page_title="NEU Steel Defect | EDA", layout="wide")
st.title("Exploratory Data Analysis")

df = load_metadata_table()

with st.sidebar:
    splits = st.multiselect("Split", sorted(df["split"].unique()))
if splits:
    df = df[df["split"].isin(splits)]

kpi_row(df)

st.subheader("Class distribution")
fig, ax = plt.subplots(figsize=(8, 4))
df["label"].value_counts().sort_index().plot(kind="bar", ax=ax)
ax.set_ylabel("Count")
st.pyplot(fig)

st.subheader("Sample image per class")
classes = sorted(df["label"].unique())
cols = st.columns(len(classes))
for col, c in zip(cols, classes):
    fp = df[df["label"] == c]["filepath"].iloc[0]
    try:
        img = Image.open(fp).convert("L")
        col.image(img, caption=c, use_container_width=True)
    except FileNotFoundError:
        col.info(f"Image not found for {c}")

st.subheader("Pixel intensity distribution (training set)")
data, _ = load_arrays()
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(data["X_train"].flatten(), bins=50, color="steelblue")
ax.set_xlabel("Pixel value (0-255)")
ax.set_ylabel("Frequency")
st.pyplot(fig)

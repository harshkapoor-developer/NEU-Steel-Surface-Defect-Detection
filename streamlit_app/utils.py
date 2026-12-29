"""
utils.py
Shared helpers for the NEU Steel Defect Streamlit app.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
NPZ_PATH = BASE_DIR / "neu_preprocessed.npz"
CSV_PATH = BASE_DIR / "neu_clean_data.csv"
METADATA_PATH = BASE_DIR / "model_metadata.json"


@st.cache_data
def load_metadata_table():
    """Loads the cleaned image metadata (filepath, label, split)."""
    return pd.read_csv(CSV_PATH)


@st.cache_resource(show_spinner="Loading preprocessed arrays...")
def load_arrays():
    """Loads the preprocessed train/val/test arrays and class names."""
    data = np.load(NPZ_PATH, allow_pickle=True)
    classes = list(data["classes"])
    return data, classes


@st.cache_data
def load_model_metadata():
    """Loads saved test metrics / per-class F1 scores."""
    return json.loads(METADATA_PATH.read_text())


def kpi_row(df):
    """Shows the headline numbers for the dataset."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Images", f"{len(df):,}")
    col2.metric("Classes", f"{df['label'].nunique()}")
    col3.metric("Images / class", f"{int(df['label'].value_counts().mean())}")

"""Minimal EC4A Forecaster dashboard (Streamlit). Local, offline. Functional, not polished."""

import streamlit as st

st.set_page_config(page_title="EC4A Forecaster", layout="wide")
st.title("EC4A — Compressed AIFS Forecaster (offline)")

st.sidebar.header("Input")
uploaded = st.sidebar.file_uploader("Initial state (GRIB / NetCDF)", type=["grib", "nc"])
lead_days = st.sidebar.slider("Forecast horizon (days)", 1, 5, 5)

col1, col2 = st.columns([3, 1])
with col2:
    st.metric("Peak RAM (GB)", "—")
    st.metric("Inference (s)", "—")

with col1:
    if uploaded is None:
        st.info("Upload a GRIB/NetCDF initial state to run a forecast.")
    else:
        # TODO: load ONNX (artifacts/ec4a_int8.onnx), run inference, plot maps with Cartopy.
        st.warning("Wire ONNX inference + Cartopy map rendering here.")

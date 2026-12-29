import os
import sys

import streamlit as st
from PIL import Image

# Make the src package importable when running from the app folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.predict import TumorPredictor


@st.cache_resource
def load_predictor():
    return TumorPredictor()


st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠")
st.title("🧠 Automated Brain Tumor Detection")
st.write("MRI scan upload karein aur model prediction dekhein.")
st.warning("Yeh sirf research/educational demo hai. Medical diagnosis ke liye istemal na karein.")

if not os.path.exists(config.MODEL_PATH):
    st.error("Model file nahi mili. Pehle `python -m src.train` chalayein.")
    st.stop()

uploaded = st.file_uploader("MRI image select karein", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded MRI", use_container_width=True)

    with col2:
        with st.spinner("Prediction ho rahi hai..."):
            predictor = load_predictor()
            label, probs = predictor.predict(image)

        st.subheader(f"Prediction: {label}")
        for cls, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            st.write(f"**{cls}**: {p * 100:.2f}%")
            st.progress(p)

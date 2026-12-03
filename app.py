import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = 160

st.set_page_config(page_title="Plant Species Detector", page_icon="🌱", layout="wide")


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(BASE_DIR / "best_plant_species_model.keras", compile=False)
    labels = json.loads((BASE_DIR / "species_labels.json").read_text(encoding="utf-8"))
    return model, labels


st.title("🌱 Plant Species Detector")
st.write("Flower classification using MobileNetV2")
model, labels = load_assets()
upload = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png"])
if upload is not None:
    try:
        with Image.open(upload) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Please upload a readable JPEG or PNG image.")
        st.stop()

    preview, results = st.columns(2)
    preview.subheader("Uploaded image")
    preview.image(image)
    resized = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    # The exported model rescales RGB values internally.
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    scores = model.predict(batch, verbose=0)[0]
    ranking = np.argsort(-scores)[:3]
    with results:
        st.metric("Predicted species", labels[ranking[0]].title())
        st.metric("Confidence", f"{scores[ranking[0]]:.1%}")
        st.subheader("Top 3 predictions")
        for index in ranking:
            st.progress(float(np.clip(scores[index], 0, 1)), text=f"{labels[index].title()} · {scores[index]:.1%}")

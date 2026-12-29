"""GeoVision Streamlit app:  streamlit run app.py"""
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from gradcam import grad_cam, overlay
from model import load_checkpoint, target_layer
from preprocess import decode_image, resize, to_tensor

CHECKPOINT = "checkpoints/model.pt"
NAMES = {
    "AnnualCrop": "Annual crop (agricultural land)",
    "Forest": "Forest",
    "HerbaceousVegetation": "Herbaceous vegetation",
    "Highway": "Highway",
    "Industrial": "Industrial area",
    "Pasture": "Pasture (agricultural land)",
    "PermanentCrop": "Permanent crop (agricultural land)",
    "Residential": "Residential buildings",
    "River": "River",
    "SeaLake": "Sea or lake",
}

st.set_page_config(page_title="GeoVision", page_icon="🛰️", layout="wide")


@st.cache_resource
def get_model(path, _mtime):
    return load_checkpoint(path)


st.title("🛰️ GeoVision")
st.caption("Land-cover classification of satellite images, with Grad-CAM explanations")

if not Path(CHECKPOINT).exists():
    st.error(f"No trained model found at `{CHECKPOINT}`. Run `python train.py` first.")
    st.stop()

model, ckpt = get_model(CHECKPOINT, Path(CHECKPOINT).stat().st_mtime)
classes, metrics = ckpt["classes"], ckpt["metrics"]
label = lambda c: NAMES.get(c, c)

threshold = st.sidebar.slider("Low-confidence warning below", 0.0, 1.0, 0.6, 0.05)
alpha = st.sidebar.slider("Heatmap strength", 0.1, 0.8, 0.4, 0.05)
st.sidebar.write(f"Model: **{ckpt['arch']}**")
st.sidebar.info("Trained on 64×64 Sentinel-2 tiles (about 640 m across). "
                "Other sources or zoom levels may be classified wrongly.")

single, stats, perf = st.tabs(["Classify", "Classification statistics", "Model performance"])

with single:
    files = st.file_uploader("Upload satellite image(s)", accept_multiple_files=True,
                             type=["jpg", "jpeg", "png", "tif", "tiff"])
    results = []
    for f in files or []:
        data = f.getvalue()
        try:
            img = decode_image(data)
        except ValueError as err:
            st.error(f"{f.name}: {err}")
            continue
        cam, probs = grad_cam(model, target_layer(model, ckpt["arch"]),
                              to_tensor(img).unsqueeze(0))
        top = int(probs.argmax())
        results.append({"id": hashlib.md5(data).hexdigest(), "file": f.name,
                        "class": label(classes[top]), "confidence": float(probs[top])})

        st.subheader(f.name)
        c1, c2, c3 = st.columns([1, 1, 1.3])
        shown = resize(img)
        c1.image(shown, caption="Input", width="stretch")
        c2.image(overlay(shown, cam, alpha), caption="Grad-CAM: red = most influential",
                 width="stretch")
        c3.metric("Predicted land cover", label(classes[top]))
        c3.metric("Confidence", f"{probs[top]:.1%}")
        if probs[top] < threshold:
            c3.warning("Low confidence: check this image manually.")
        order = probs.argsort()[::-1][:3]
        for i in order:
            c3.progress(float(probs[i]), text=f"{label(classes[i])}: {probs[i]:.1%}")

with stats:
    if not results:
        st.write("Upload images in the Classify tab to see statistics.")
    else:
        df = pd.DataFrame(results).drop_duplicates("id").drop(columns="id")
        a, b, c = st.columns(3)
        a.metric("Images classified", len(df))
        b.metric("Mean confidence", f"{df.confidence.mean():.1%}")
        c.metric("Low-confidence images", int((df.confidence < threshold).sum()))
        counts = df["class"].value_counts()
        st.bar_chart(counts, y_label="Images")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"confidence": st.column_config.NumberColumn(format="percent")})
        st.download_button("Download CSV", df.to_csv(index=False), "results.csv", "text/csv")

with perf:
    a, b = st.columns(2)
    a.metric("Test accuracy", f"{metrics['test_accuracy']:.2%}")
    b.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    st.subheader("Per class")
    st.dataframe(pd.DataFrame(metrics["per_class"]).T.rename(index=label), width="stretch")
    st.subheader("Confusion matrix (rows = true, columns = predicted)")
    names = [label(c) for c in classes]
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=names, columns=names),
                 width="stretch")

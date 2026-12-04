"""
Explainable Deepfake Detection - Streamlit app.

Efficient and Explainable Deepfake Detection using Lightweight Hierarchical Model Compression.
Runs the compressed INT8 ONNX models on the CPU and explains each decision with Grad-CAM Lite
and feature-level attribution (no backward pass).
"""
from __future__ import annotations

import json
import os
import tempfile

import glob

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))


def join_split_files() -> None:
    """Files larger than the upload limit are stored as name.part0, name.part1, ...; rebuild them once."""
    for first in glob.glob(os.path.join(HERE, "**", "*.part0"), recursive=True):
        target = first[: -len(".part0")]
        if os.path.exists(target):
            continue
        parts = sorted(glob.glob(target + ".part*"), key=lambda p: int(p.rsplit(".part", 1)[1]))
        with open(target + ".tmp", "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    out.write(f.read())
        os.replace(target + ".tmp", target)


join_split_files()

from detector import DeepfakeDetector, IMAGE_EXT, VIDEO_EXT, load_config  # noqa: E402
CFG = load_config()
SAMPLES = json.load(open(os.path.join(HERE, "samples", "samples.json"), encoding="utf-8"))

MODEL_NAMES = {
    "S int8 (no pruning)": "S int8 - compressed without pruning (INT8, 3.9 MB, recommended)",
    "S*": "S* - final compressed model (pruned + INT8, 2.5 MB, smallest)",
}
EXPLAIN = {
    "Signs of manipulation (recommended)": "fake",
    "The class the model decided (thesis setting)": "decision",
}

st.set_page_config(page_title="Explainable Deepfake Detection", page_icon=":mag:", layout="wide")


@st.cache_resource(show_spinner="Loading the models...")
def get_detector(model: str) -> DeepfakeDetector:
    return DeepfakeDetector(model, CFG, threads=2)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    model = st.radio("Model", list(MODEL_NAMES), format_func=lambda k: MODEL_NAMES[k])
    explain_label = st.radio("Heat map shows", list(EXPLAIN))
    st.divider()
    with st.expander("About the models"):
        rows = [dict(Model=k, **{"Test AUC": v["test_auc"], "FF++ AUC": v["ffpp_auc"], "Size (MB)": v["size_mb"],
                                 "Threshold": round(v["threshold"], 3)}) for k, v in CFG["models"].items()]
        st.dataframe(pd.DataFrame(rows).set_index("Model"))
        st.caption("Results on the full test sets (Kaggle notebook NB5). The threshold was chosen on the validation set.")
    with st.expander("How it works"):
        st.markdown(
            "1. Takes up to 32 evenly spaced frames from the video\n"
            "2. Finds the face in each frame (RetinaFace)\n"
            "3. Scores each face with the compressed INT8 model on the CPU\n"
            "4. Averages the scores: **fake** if the average reaches the model's threshold\n"
            "5. Explains the result: **Grad-CAM Lite** shows where the model looked, and "
            "**feature attribution** shows which learned features mattered")

# ------------------------------------------------------------------ main
st.title("Explainable Deepfake Detection")
st.caption("Efficient and Explainable Deepfake Detection using Lightweight Hierarchical Model Compression")

st.subheader("1. Choose a video")
source = st.radio("Video source", ["Use a demonstration sample", "Upload my own"], horizontal=True, label_visibility="collapsed")

path, sample = None, None
if source == "Use a demonstration sample":
    names = [s["name"] for s in SAMPLES]
    pick = st.selectbox("Demonstration sample", names)
    sample = SAMPLES[names.index(pick)]
    path = os.path.join(HERE, "samples", sample["file"])
    c1, c2 = st.columns([1, 2])
    with c1:
        st.video(path)
    with c2:
        st.markdown(f"**Source:** {sample['source']}  \n**True label:** {sample['truth']}")
        st.caption("DFDC test-split videos: held out from training, from people the model never saw. "
                   "Chosen to show clear results; see 'About the models' for accuracy on the full test set.")
else:
    up = st.file_uploader("Upload a video or a face photo",
                          type=sorted(e[1:] for e in VIDEO_EXT | IMAGE_EXT))
    if up is not None:
        key = f"{up.name}:{up.size}"
        if st.session_state.get("upload_key") != key:
            tmp = os.path.join(tempfile.gettempdir(), "dfd_" + os.path.basename(up.name))
            with open(tmp, "wb") as f:
                f.write(up.getbuffer())
            st.session_state.update(upload_key=key, upload_path=tmp)
        path = st.session_state["upload_path"]
        if os.path.splitext(path)[1].lower() in IMAGE_EXT:
            st.image(path, width=320)
        else:
            st.video(path)

st.subheader("2. Analyse")
run = st.button("Analyse video", type="primary", disabled=path is None)

if run and path:
    bar = st.progress(0.0, text="Starting...")
    try:
        det = get_detector(model)
        res = det.analyse(path, EXPLAIN[explain_label],
                          progress=lambda frac, desc="": bar.progress(min(frac, 1.0), text=desc))
    except ValueError as e:
        bar.empty()
        st.error(str(e))
        st.stop()
    bar.empty()
    st.session_state["result"] = dict(res=res, sample=sample, model=model, explain=explain_label)

# ------------------------------------------------------------------ results
out = st.session_state.get("result")
if out:
    res, smp = out["res"], out["sample"]
    st.subheader("3. Result")
    if res.verdict == "NO FACE":
        st.warning(f"No face was found in the {res.n_frames_sampled} frames checked. Try a video where a face is clearly visible.")
        st.stop()

    fake = res.verdict == "FAKE"
    text = "LIKELY FAKE - signs of manipulation found" if fake else "LIKELY REAL - no clear signs of manipulation"
    (st.error if fake else st.success)(f"### {text}")
    if smp is not None and smp["file"] == res.source:
        ok = smp["truth"] == res.verdict
        st.markdown(f"True label of this sample: **{smp['truth']}** - the model was **{'correct' if ok else 'wrong'}**.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fake score", f"{res.score:.3f}", help="Average probability of 'fake' over the faces analysed")
    m2.metric("Decision threshold", f"{res.threshold:.3f}", help="Score at or above this value = FAKE")
    m3.metric("Faces analysed", f"{res.n_faces} / {res.n_frames_sampled} frames")
    m4.metric("Model time per face", f"{res.timing_ms.get('model_per_face', 0):.1f} ms")
    st.caption(f"Model: {MODEL_NAMES[out['model']]} | Heat map shows: {out['explain']}")

    st.markdown("#### Where the model looked (Grad-CAM Lite)")
    st.caption("Red and yellow = regions that drove the decision. Hover over an image to enlarge it.")
    faces = res.faces
    step = max(1, len(faces) // 8)
    shown = faces[::step][:8]
    for i in range(0, len(shown), 4):
        cols = st.columns(4)
        for col, f in zip(cols, shown[i:i + 4]):
            col.image(f.overlay_rgb, caption=f"frame {f.frame_index} - fake prob {f.prob:.2f}", width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Fake probability per frame")
        chart = pd.DataFrame({"fake probability": [f.prob for f in faces],
                              "threshold": [res.threshold] * len(faces)},
                             index=pd.Index([f.frame_index for f in faces], name="frame"))
        st.line_chart(chart, height=260)
    with c2:
        st.markdown("#### Most important features")
        attr = pd.DataFrame({"feature channel": [f"ch {c}" for c, _ in res.top_channels],
                             "attribution": [b for _, b in res.top_channels]})
        st.bar_chart(attr, x="feature channel", y="attribution", height=260, sort="-attribution")
        st.caption("Feature-level attribution (eq. 3.17): the 10 learned feature channels that contributed most.")

    with st.expander("Technical details and report"):
        rep = res.summary()
        st.json(rep, expanded=False)
        st.download_button("Download report (JSON)", json.dumps(rep, indent=2),
                           file_name=f"deepfake_report_{os.path.splitext(res.source)[0]}.json", mime="application/json")

st.divider()
st.caption("Research prototype. Scores come from models trained on the DFDC dataset; accuracy on other kinds of "
           "manipulation is limited. Do not use the result as the only evidence.")

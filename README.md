# Explainable Deepfake Detection (Streamlit)

Web app for *Efficient and Explainable Deepfake Detection using Lightweight Hierarchical Model Compression*.
Pick a sample video or upload your own. The app finds the face in sampled frames and scores it with a compressed
INT8 model on the CPU. It then shows where the model looked (Grad-CAM Lite) and which learned features mattered
(feature-level attribution).

## Using the app
1. **Choose a video:** pick one of the 6 demonstration clips (DFDC test split, never used in training), or upload a video or face photo.
2. **Analyse:** press **Analyse video**.
3. **Read the result:** you get the verdict, the fake score against the decision threshold, Grad-CAM Lite heat maps, the fake probability per frame and the top feature channels. A JSON report can be downloaded.

The sidebar switches between the two models and between the two heat-map modes.

| Model | File | Size | Test AUC | FF++ AUC |
|---|---|---|---|---|
| S\* – pruned + INT8 (final thesis model) | `models/S_star_int8.onnx` | 2.5 MB | 0.637 | 0.541 |
| S int8 – INT8 without pruning | `models/S_int8_unpruned.onnx` | 3.9 MB | 0.744 | 0.597 |

## Deploying on Streamlit Community Cloud
1. Put this folder in a GitHub repository.
2. On share.streamlit.io, choose **Create app**, then **Deploy a public app from GitHub**. Select the repository, branch `main` and main file `streamlit_app.py`.
3. Under **Advanced settings**, choose Python 3.12, then click **Deploy**. The first build takes a few minutes.

`packages.txt` installs the Linux libraries that OpenCV needs on Streamlit Cloud.

## Running locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Files
| File | Purpose |
|---|---|
| `streamlit_app.py` | the web interface |
| `detector.py` | the inference engine: frame sampling, RetinaFace, INT8 model, Grad-CAM Lite, attribution |
| `dfd_core.py` | the project code library (v0.4.0) from the Kaggle notebooks |
| `config.json` | models, thresholds, normalisation and preprocessing settings |
| `models/` | the two INT8 ONNX models with their head weights, and the RetinaFace (MobileNetV2) face detector |
| `samples/` | six demonstration clips from the DFDC identity-disjoint test split (3 real, 3 fake), chosen to show clear results |

## Notes
* The sample clips come from the DFDC dataset and are used for research assessment only. The dataset has its own terms of use. Accuracy on the full test sets is given in the table above.
* This is a research prototype. The models were trained on DFDC, and accuracy on other kinds of manipulation is limited.

"""
detector.py - inference engine of the Explainable Deepfake Detection system.

Pipeline (same steps as the Kaggle notebooks NB1 and NB5, see dfd_core.py):
  1. sample frames uniformly (10% of the frames, at most 32)          - dfd_core.sample_indices / read_frames
  2. detect faces with RetinaFace, keep the largest face per frame      - dfd_core.pick_face
  3. square crop with a 30% margin, resize 320 -> 224                  - dfd_core.square_crop
  4. normalise with the training-set channel statistics (eq. 3.1)      - NB1 stats.json
  5. run the INT8 ONNX model on CPU: logit z, channel means F_bar, attention maps A
  6. video score = mean of the frame probabilities (Sec. 3.4.5), compared with the validation threshold
  7. explanations without a backward pass:
       Grad-CAM Lite (eq. 3.13)            - dfd_core.gradcam_lite_np
       feature-level attribution (eq. 3.17) - dfd_core.feature_attribution_np
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("UNIFACE_CACHE_DIR", os.path.join(HERE, "models"))  # use the bundled RetinaFace weights

import dfd_core as dc  # noqa: E402  (project code; only numpy/pandas/cv2 are needed for the parts used here)

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_config(path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        return json.load(f)


@dataclass
class FaceResult:
    frame_index: int
    prob: float
    logit: float
    box: tuple
    crop_rgb: np.ndarray          # 224x224 face crop shown to the model
    cam: np.ndarray               # 7x7 Grad-CAM Lite map
    overlay_rgb: np.ndarray = None


@dataclass
class Result:
    source: str
    kind: str                     # "video" or "image"
    model: str
    verdict: str                  # "FAKE", "REAL" or "NO FACE"
    score: float                  # mean frame probability of "fake"
    threshold: float
    n_frames_sampled: int
    n_faces: int
    faces: list = field(default_factory=list)
    top_channels: list = field(default_factory=list)   # [(channel, beta), ...]
    timing_ms: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return dict(source=self.source, kind=self.kind, model=self.model, verdict=self.verdict,
                    score=round(self.score, 4), threshold=round(self.threshold, 4),
                    frames_sampled=self.n_frames_sampled, faces_scored=self.n_faces,
                    frame_probs=[round(f.prob, 4) for f in self.faces],
                    top_channels=[(int(c), round(float(b), 4)) for c, b in self.top_channels],
                    timing_ms={k: round(v, 1) for k, v in self.timing_ms.items()})


class FaceFinder:
    """RetinaFace (MobileNetV2 backbone, ONNX) - the same single-stage detector family used to build
    the training crops (Sec. 3.3), run on CPU without PyTorch."""

    def __init__(self, confidence: float = 0.95):
        from uniface import RetinaFace
        self.det = RetinaFace(confidence_threshold=min(confidence, 0.9), providers=["CPUExecutionProvider"])
        self.confidence = confidence

    def __call__(self, frame_bgr: np.ndarray) -> list[dict]:
        faces = self.det.detect(frame_bgr)
        out = [dict(box=np.asarray(f.bbox, float), score=float(f.confidence)) for f in faces]
        strong = [f for f in out if f["score"] >= self.confidence]
        return strong or out   # fall back to weaker detections rather than skip the frame


class DeepfakeDetector:
    def __init__(self, model: str | None = None, config: dict | None = None, threads: int | None = None):
        self.cfg = config or load_config()
        self.model_name = model or self.cfg["default_model"]
        m = self.cfg["models"][self.model_name]
        self.threshold = float(m["threshold"])
        self.sess = dc.ort_session(os.path.join(HERE, m["onnx"]), threads or self.cfg.get("threads", 4))
        head = np.load(os.path.join(HERE, m["head"]))
        self.w = head["w"].astype(np.float32)            # folded head weights [M, N]
        norm = self.cfg["normalisation"]
        self.mean = np.asarray(norm["mean"], np.float32) * 255.0
        self.std = np.asarray(norm["std"], np.float32) * 255.0
        self.pp = self.cfg["preprocessing"]
        self.faces = FaceFinder(self.pp["face_confidence"])

    # ---------------------------------------------------------------- preprocessing
    def _frames(self, path: str):
        ext = os.path.splitext(path)[1].lower()
        if ext in IMAGE_EXT:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # handles non-ASCII Windows paths
            if img is None:
                raise ValueError(f"Cannot read image: {path}")
            return "image", [img], [0]
        info = dc.video_info(path)
        if info["n_frames"] <= 0:
            raise ValueError(f"Cannot read video (no frames): {path}")
        idx = dc.sample_indices(info["n_frames"], self.pp["frame_rate"], self.pp["frame_cap"])
        frames, got = dc.read_frames(path, idx)
        if not frames:
            raise ValueError(f"No frames could be decoded from: {path}")
        return "video", frames, got

    def _normalise(self, crops_rgb: list[np.ndarray]) -> np.ndarray:
        x = (np.stack(crops_rgb).astype(np.float32) - self.mean) / self.std
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    # ---------------------------------------------------------------- inference
    def analyse(self, path: str, explain: str = "decision", progress=None) -> Result:
        """explain: 'decision' = map of the class that was decided (thesis setting);
                 'fake'     = map of the evidence for 'fake', whatever the decision."""
        t = {}
        t0 = time.perf_counter()
        kind, frames, idx = self._frames(path)
        t["decode"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        crops, boxes, used = [], [], []
        for k, (fr, i) in enumerate(zip(frames, idx)):
            if progress:
                progress((k + 1) / len(frames), desc=f"Detecting faces {k + 1}/{len(frames)}")
            face = dc.pick_face(self.faces(fr))
            if face is None:
                continue
            crop_bgr, _ = dc.square_crop(fr, face["box"], self.pp["face_margin"],
                                         self.pp["crop_size_1"], self.pp["crop_size_2"])
            crops.append(np.ascontiguousarray(crop_bgr[:, :, ::-1]))     # model was trained on RGB crops
            boxes.append(tuple(int(v) for v in face["box"][:4]))
            used.append(i)
        t["face_detection"] = (time.perf_counter() - t0) * 1000

        name = os.path.basename(path)
        if not crops:
            return Result(name, kind, self.model_name, "NO FACE", float("nan"), self.threshold,
                          len(frames), 0, timing_ms=t)

        t0 = time.perf_counter()
        z, Fbar, A = self.sess.run(None, {"x": self._normalise(crops)})
        t["model_total"] = (time.perf_counter() - t0) * 1000
        t["model_per_face"] = t["model_total"] / len(crops)
        z = np.asarray(z, np.float64).reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-z))
        score = float(probs.mean())                            # video decision = mean frame probability
        fake = score >= self.threshold
        verdict = "FAKE" if fake else "REAL"

        t0 = time.perf_counter()
        target_fake = fake if explain == "decision" else True
        sign = np.full(len(z), 1.0 if target_fake else -1.0)
        cams = dc.gradcam_lite_np(z, Fbar, A, self.w, sign)
        beta = dc.feature_attribution_np(Fbar, self.w).mean(0)
        top = np.argsort(beta)[::-1][:10]
        t["explanation"] = (time.perf_counter() - t0) * 1000

        faces = [FaceResult(int(i), float(p), float(l), b, c, cam, overlay(c, cam))
                 for i, p, l, b, c, cam in zip(used, probs, z, boxes, crops, cams)]
        return Result(name, kind, self.model_name, verdict, score, self.threshold, len(frames), len(faces),
                      faces, [(int(c), float(beta[c])) for c in top], t)


def overlay(crop_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Up-sample the 7x7 map to the crop and blend it as a heat map (red = most important region)."""
    h, w = crop_rgb.shape[:2]
    c = cam.astype(np.float32)
    c = c / (c.max() + 1e-9) if c.max() > 0 else c
    up = cv2.resize(c, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32)
    a = (alpha * np.sqrt(up))[:, :, None]          # transparent where the map is zero, opaque-ish where it peaks
    return (crop_rgb * (1 - a) + heat * a).astype(np.uint8)

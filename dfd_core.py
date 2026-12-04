"""
dfd_core.py - shared code for
"Efficient and Explainable Deepfake Detection using Lightweight Hierarchical Model Compression".

Upload this single file to Kaggle as a (private) dataset, attach it to every notebook, and import it:

    import sys, glob
    sys.path.insert(0, os.path.dirname(glob.glob('/kaggle/input/**/dfd_core.py', recursive=True)[0]))
    import dfd_core as dc

Sections
    1. config and utilities               5. normalisation, augmentation, datasets
    2. manifests (DFDC, FF++)             6. model: backbones B1-B5 + WS-DAN attention + linear head (Sec. 3.4.1-3.4.3)
    3. video decoding, face detection     7. training (WS-DAN crop/drop + centre loss), prediction, metrics
       and cropping into zip "packs"      8. command-line entry (used by NB2 to train on two GPUs at once)
    4. identity clustering and the identity-disjoint split (Sec. 3.2)

Methodology section numbers refer to Chapter Three of the project document.
"""
from __future__ import annotations

__version__ = "0.4.0"

import argparse
import glob

import json

import os
import math
import random
import sys

import time
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

# ======================================================================================
# 1. Config and utilities
# ======================================================================================
SEED = 42
INPUT_ROOT = os.environ.get("DFD_INPUT", "/kaggle/input")
WORK = os.environ.get("DFD_WORK", "/kaggle/working")

# Candidate backbones (Sec. 3.4.1). Keys are the short names used everywhere else.
BACKBONES = {
    "mobilenetv3_small": dict(code="B1", family="conv", timm="mobilenetv3_small_100.lamb_in1k"),
    "efficientnet_lite0": dict(code="B2", family="conv", timm="efficientnet_lite0.ra_in1k"),
    "shufflenetv2": dict(code="B3", family="conv", timm=None),  # torchvision
    "tinyvit_5m": dict(code="B4", family="attention", timm="tiny_vit_5m_224.dist_in22k_ft_in1k"),
    "mobilevit_xs": dict(code="B5", family="attention", timm="mobilevit_xs.cvnets_in1k"),
}

# Hyper-parameters of Table 3.4 (initial values).
DEFAULT_TRAIN_CFG = dict(
    M=32, theta_c=0.5, theta_d=0.5, beta=0.05, center_weight=1.0, kd_T=4.0, kd_lambda=0.7,
    batch_size=32, lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4,
    epochs=30, patience=5, frames_per_video=8, val_frames_per_video=8,
    num_workers=4, amp=True, pretrained=True, head_bn=True, max_hours=None, seed=SEED,
)

# Official FaceForensics++ test split (github.com/ondyari/FaceForensics, dataset/splits/test.json).
FFPP_TEST_PAIRS = [
    ["953", "974"], ["012", "026"], ["078", "955"], ["623", "630"], ["919", "015"], ["367", "371"], ["847", "906"],
    ["529", "633"], ["418", "507"], ["227", "169"], ["389", "480"], ["821", "812"], ["670", "661"], ["158", "379"],
    ["423", "421"], ["352", "319"], ["579", "701"], ["488", "399"], ["695", "422"], ["288", "321"], ["705", "707"],
    ["306", "278"], ["865", "739"], ["995", "233"], ["755", "759"], ["467", "462"], ["314", "347"], ["741", "731"],
    ["970", "973"], ["634", "660"], ["494", "445"], ["706", "479"], ["186", "170"], ["176", "190"], ["380", "358"],
    ["214", "255"], ["454", "527"], ["425", "485"], ["388", "308"], ["384", "932"], ["035", "036"], ["257", "420"],
    ["924", "917"], ["114", "102"], ["732", "691"], ["550", "452"], ["280", "249"], ["842", "714"], ["625", "650"],
    ["024", "073"], ["044", "945"], ["896", "128"], ["862", "047"], ["607", "683"], ["517", "521"], ["682", "669"],
    ["138", "142"], ["552", "851"], ["376", "381"], ["000", "003"], ["048", "029"], ["724", "725"], ["608", "675"],
    ["386", "154"], ["220", "219"], ["801", "855"], ["161", "141"], ["949", "868"], ["880", "135"], ["429", "404"],
]
FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def find_paths(pattern: str, root: str | None = None) -> list[str]:
    """Recursive glob under the Kaggle input root (mount layouts change; never hard-code)."""
    root = root or INPUT_ROOT
    return sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))


def read_any_table(path: str) -> pd.DataFrame:
    """Read a table whose format is not known in advance (csv / parquet / feather / pickle / json)."""
    readers = [pd.read_parquet, pd.read_feather, pd.read_pickle, lambda p: pd.read_csv(p, low_memory=False), lambda p: pd.read_json(p, orient="index")]
    ext = os.path.splitext(path)[1].lower()
    order = {".csv": 3, ".parquet": 0, ".feather": 1, ".pkl": 2, ".json": 4}.get(ext)
    if order is not None:
        readers = [readers[order]] + [r for i, r in enumerate(readers) if i != order]
    last = None
    for r in readers:
        try:
            df = r(path)
            if isinstance(df, pd.DataFrame) and len(df.columns) > 1:
                return df
        except Exception as e:  # noqa: BLE001
            last = e
    raise ValueError(f"could not read {path}: {last}")


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ======================================================================================
# 2. Manifests
# ======================================================================================
def locate_dfdc_parts(root: str | None = None) -> list[str]:
    """Directories named dfdc_train_part_* that directly contain .mp4 files."""
    out = []
    for d in find_paths("dfdc_train_part_*", root):
        if os.path.isdir(d) and any(n.endswith(".mp4") for n in os.listdir(d)):
            out.append(d)
    return sorted(set(out))


def _norm_label(v) -> int:
    if isinstance(v, str):
        return 1 if v.strip().upper() == "FAKE" else 0
    return int(v)


def _stem(name) -> str:
    if not isinstance(name, str) or not name or name.lower() == "nan":
        return ""
    return os.path.splitext(os.path.basename(name))[0]


def load_dfdc_labels(part_dirs: list[str], metadata_table: str | None = None) -> pd.DataFrame:
    """Labels from each part's metadata.json; anything missing is filled from the
    'train-set-metadata-for-dfdc' table (zaharch) if it is attached."""
    rows = []
    for d in part_dirs:
        mj = os.path.join(d, "metadata.json")
        if os.path.exists(mj):
            with open(mj) as f:
                meta = json.load(f)
            for fn, m in meta.items():
                rows.append(dict(vid=_stem(fn), label=_norm_label(m.get("label", "REAL")),
                                 original=_stem(m.get("original"))))
    labels = pd.DataFrame(rows, columns=["vid", "label", "original"])
    if metadata_table is None:
        cands = [p for p in find_paths("*") if "train-set-metadata-for-dfdc" in p and os.path.isfile(p)]
        metadata_table = cands[0] if cands else None
    if metadata_table:
        t = read_any_table(metadata_table)
        t.columns = [c.lower() for c in t.columns]
        fcol = "filename" if "filename" in t.columns else t.columns[0]
        t = pd.DataFrame(dict(vid=t[fcol].map(_stem), label=t["label"].map(_norm_label),
                              original=t.get("original", pd.Series([""] * len(t))).map(_stem)))
        t = t.drop_duplicates("vid")
        labels = pd.concat([labels, t[~t.vid.isin(set(labels.vid))]], ignore_index=True)
    return labels.drop_duplicates("vid")


def build_dfdc_manifest(root: str | None = None, metadata_table: str | None = None) -> pd.DataFrame:
    parts = locate_dfdc_parts(root)
    if not parts:
        raise FileNotFoundError("no dfdc_train_part_* folders with .mp4 files under " + (root or INPUT_ROOT))
    rows = []
    for d in parts:
        part = os.path.basename(d.rstrip("/"))
        for e in os.scandir(d):
            if e.name.endswith(".mp4"):
                rows.append(dict(vid=_stem(e.name), path=e.path, part=part))
    vids = pd.DataFrame(rows)
    labels = load_dfdc_labels(parts, metadata_table)
    m = vids.merge(labels, on="vid", how="left")
    missing = m.label.isna().sum()
    if missing:
        log(f"WARNING: {missing} videos have no label and are dropped")
        m = m[m.label.notna()]
    m["label"] = m.label.astype(int)
    m["original"] = m.original.fillna("")
    m.loc[m.label == 0, "original"] = ""
    m["dataset"] = "dfdc"
    return m.sort_values(["part", "vid"]).reset_index(drop=True)


def build_ffpp_manifest(root: str | None = None, methods=FFPP_METHODS, pairs=FFPP_TEST_PAIRS) -> pd.DataFrame:
    """The 700 FF++ (c23) test videos: 140 originals + 140 fakes for each of the four methods."""
    files = [p for p in find_paths("*.mp4", root)]
    by_dir = defaultdict(dict)
    for p in files:
        parts = p.split(os.sep)
        for key in ["original"] + list(methods) + ["original_sequences"]:
            if key in parts:
                by_dir[key if key != "original_sequences" else "original"][_stem(p)] = p
    rows = []
    ids = sorted({v for pr in pairs for v in pr})
    for vid in ids:
        p = by_dir["original"].get(vid)
        if p:
            rows.append(dict(vid=f"ffpp_original_{vid}", path=p, method="original", label=0, original="", target=vid))
    for meth in methods:
        for a, b in pairs:
            for t, s in [(a, b), (b, a)]:
                p = by_dir[meth].get(f"{t}_{s}")
                if p:
                    rows.append(dict(vid=f"ffpp_{meth}_{t}_{s}", path=p, method=meth, label=1,
                                     original=f"ffpp_original_{t}", target=t))
    m = pd.DataFrame(rows)
    if len(m) == 0:
        raise FileNotFoundError("no FaceForensics++ test videos found under " + (root or INPUT_ROOT))
    m["dataset"], m["split"] = "ffpp", "ffpp_test"
    exp = 140 + 140 * len(methods)
    if len(m) != exp:
        log(f"WARNING: found {len(m)} FF++ test videos, expected {exp}")
    return m.reset_index(drop=True)


# ======================================================================================
# 3. Video decoding, face detection, cropping, packs
# ======================================================================================
def video_info(path: str) -> dict:
    import cv2
    cap = cv2.VideoCapture(path)
    info = dict(n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps=float(cap.get(cv2.CAP_PROP_FPS)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def sample_indices(n_frames: int, rate: float = 0.10, cap: int | None = 32, min_n: int = 1) -> np.ndarray:
    """Uniformly spaced frame indices: rate * n_frames frames (Sec. 3.3), capped for long clips."""
    if n_frames <= 0:
        return np.array([], dtype=int)
    n = max(min_n, int(round(rate * n_frames)))
    if cap:
        n = min(n, cap)
    n = min(n, n_frames)
    return np.unique(((np.arange(n) + 0.5) * n_frames / n).astype(int))


def read_frames(path: str, indices) -> tuple[list[np.ndarray], list[int]]:
    """Decode only the requested frames (BGR). grab() every frame, retrieve() the sampled ones."""
    import cv2
    want = set(int(i) for i in indices)
    last = max(want) if want else -1
    cap = cv2.VideoCapture(path)
    frames, got, i = [], [], 0
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok and fr is not None:
                frames.append(fr)
                got.append(i)
        i += 1
    cap.release()
    return frames, got


def _decode_job(job):
    """Worker: decode one video's sampled frames (runs in a CPU process, never touches CUDA)."""
    vid, path, rate, cap = job
    try:
        info = video_info(path)
        idx = sample_indices(info["n_frames"], rate, cap)
        frames, got = read_frames(path, idx)
        return vid, frames, got, info, None
    except Exception as e:  # noqa: BLE001
        return vid, [], [], {}, repr(e)


class FaceDetector:
    """RetinaFace (single-stage detector with 5-point landmarks) from the batch-face package."""

    def __init__(self, device: str = "cuda:0", network: str = "resnet50", weights: str | None = None,
                 threshold: float = 0.95, max_size: int = 960, batch_size: int = 16):
        from batch_face import RetinaFace
        gpu = int(device.split(":")[1]) if device.startswith("cuda") else -1
        self.det = RetinaFace(gpu_id=gpu, model_path=weights, network=network, fp16=gpu >= 0)
        self.threshold, self.max_size, self.batch_size = threshold, max_size, batch_size

    def __call__(self, frames: list[np.ndarray]) -> list[list[dict]]:
        if not frames:
            return []
        h = max(f.shape[0] for f in frames)
        w = max(f.shape[1] for f in frames)
        # Frames from one video share a size; frames are BGR, which is what RetinaFace was trained on.
        out = self.det(frames, threshold=self.threshold, max_size=min(self.max_size, max(h, w)),
                       batch_size=self.batch_size, return_dict=True)
        return [[dict(box=np.asarray(f["box"], float), kps=np.asarray(f["kps"], float), score=float(f["score"]))
                 for f in faces] for faces in out]


def pick_face(faces: list[dict]):
    """Largest detected face (area x score). Returns None if the frame has no face."""
    if not faces:
        return None
    return max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]) * f["score"])


def square_crop(frame: np.ndarray, box, margin: float = 0.30, size1: int = 320, size2: int = 224):
    """Expand the box by `margin` (30%: keeps the blending boundary), crop a square, resize to
    320x320 then 224x224 (Sec. 3.3). Returns (crop, (x0, y0, side)) in original-frame pixels,
    so FF++ masks can later be cropped with exactly the same transform."""
    import cv2
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1.0 + margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    H, W = frame.shape[:2]
    pad = max(0, -x0, -y0, x0 + s - W, y0 + s - H)
    src = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0) if pad else frame
    crop = src[y0 + pad:y0 + pad + s, x0 + pad:x0 + pad + s]
    interp = cv2.INTER_AREA if s > size1 else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (size1, size1), interpolation=interp)
    if size2 and size2 != size1:
        crop = cv2.resize(crop, (size2, size2), interpolation=cv2.INTER_AREA)
    return crop, (x0, y0, s)


def encode_jpg(img_bgr: np.ndarray, quality: int = 95) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


class PackWriter:
    """Face crops are stored as JPEGs inside uncompressed zip files ("packs", extension .pack so Kaggle
    does not auto-extract them). This keeps the output to a few dozen files instead of ~140k."""

    def __init__(self, out_dir: str, prefix: str, videos_per_pack: int = 500):
        self.out_dir, self.prefix, self.vpp = out_dir, prefix, videos_per_pack
        os.makedirs(out_dir, exist_ok=True)
        self.k = len(glob.glob(os.path.join(out_dir, f"{prefix}_*.pack")))
        self.zf, self.n_vid = None, 0

    def _open(self):
        self.name = f"{self.prefix}_{self.k:03d}.pack"
        self.zf = zipfile.ZipFile(os.path.join(self.out_dir, self.name), "w", compression=zipfile.ZIP_STORED)

    def add_video(self, items: list[tuple[str, bytes]]) -> str:
        if self.zf is None:
            self._open()
        for member, data in items:
            self.zf.writestr(member, data)
        self.n_vid += 1
        name = self.name
        if self.n_vid >= self.vpp:
            self.close()
        return name

    def close(self):
        if self.zf is not None:
            self.zf.close()
            self.zf, self.n_vid = None, 0
            self.k += 1


class PackReader:
    """Random access to crops in packs; one zip handle per process (safe with DataLoader workers)."""

    def __init__(self, pack_paths: dict[str, str]):
        self.pack_paths = pack_paths
        self._h, self._pid = {}, None

    def read(self, pack: str, member: str) -> np.ndarray:
        import cv2
        if self._pid != os.getpid():
            self._h, self._pid = {}, os.getpid()
        zf = self._h.get(pack)
        if zf is None:
            zf = self._h[pack] = zipfile.ZipFile(self.pack_paths[pack], "r")
        img = cv2.imdecode(np.frombuffer(zf.read(member), np.uint8), cv2.IMREAD_COLOR)
        return img[:, :, ::-1].copy()  # RGB


FACE_COLS = ["vid", "frame", "pack", "member", "x0", "y0", "side", "bx1", "by1", "bx2", "by2",
             "score", "n_faces", "kps", "H", "W"]


def done_videos(roots: list[str]) -> set[str]:
    done = set()
    for r in roots:
        for p in glob.glob(os.path.join(r, "**", "faces_*.csv"), recursive=True):
            done |= set(pd.read_csv(p, usecols=["vid"]).vid)
        for p in glob.glob(os.path.join(r, "**", "noface_*.txt"), recursive=True):
            done |= set(open(p).read().split())
    return done


def extract_faces(manifest: pd.DataFrame, out_dir: str, tag: str, detector: FaceDetector, pool=None,
                  rate: float = 0.10, cap: int = 32, margin: float = 0.30, videos_per_pack: int = 500,
                  skip: set | None = None, time_budget_h: float | None = None, chunk: int = 16) -> pd.DataFrame:
    """Sec. 3.3 pipeline for every video in `manifest`: sample frames -> RetinaFace -> 30% margin ->
    320 -> 224 crop -> JPEG into packs. Writes out_dir/faces_<tag>.csv incrementally (resumable)."""
    t0 = time.time()
    skip = skip or set()
    todo = manifest[~manifest.vid.isin(skip)]
    log(f"[{tag}] {len(todo)} videos to process ({len(manifest) - len(todo)} already done)")
    csv_path = os.path.join(out_dir, f"faces_{tag}.csv")
    nf_path = os.path.join(out_dir, f"noface_{tag}.txt")
    os.makedirs(out_dir, exist_ok=True)
    writer = PackWriter(out_dir, tag, videos_per_pack)
    jobs = [(r.vid, r.path, rate, cap) for r in todo.itertuples()]
    n_done, n_crops = 0, 0
    header = not os.path.exists(csv_path)
    for c0 in range(0, len(jobs), chunk):
        if time_budget_h and (time.time() - t0) / 3600 > time_budget_h:
            log(f"[{tag}] time budget reached; stopping cleanly. Re-run to continue.")
            break
        part = jobs[c0:c0 + chunk]
        results = pool.imap(_decode_job, part) if pool is not None else map(_decode_job, part)
        rows = []
        for vid, frames, idx, info, err in results:
            if err or not frames:
                with open(nf_path, "a") as f:
                    f.write(vid + "\n")
                continue
            dets = detector(frames)
            items = []
            for fr, i, faces in zip(frames, idx, dets):
                face = pick_face(faces)
                if face is None:
                    continue  # frames without a face are discarded (Sec. 3.3)
                crop, (x0, y0, s) = square_crop(fr, face["box"], margin)
                member = f"{vid}/{i:05d}.jpg"
                items.append((member, encode_jpg(crop)))
                b = face["box"]
                rows.append([vid, i, None, member, x0, y0, s, b[0], b[1], b[2], b[3], face["score"], len(faces),
                             json.dumps([round(float(v), 1) for v in face["kps"].ravel()]),
                             fr.shape[0], fr.shape[1]])
            if not items:
                with open(nf_path, "a") as f:
                    f.write(vid + "\n")
                continue
            pack = writer.add_video(items)
            for r in rows[len(rows) - len(items):]:
                r[2] = pack
            n_crops += len(items)
        n_done += len(part)
        if rows:
            pd.DataFrame(rows, columns=FACE_COLS).to_csv(csv_path, mode="a", header=header, index=False)
            header = False
        el = time.time() - t0
        if (c0 // chunk) % 10 == 0 or n_done == len(jobs):
            eta = el / max(n_done, 1) * (len(jobs) - n_done)
            log(f"[{tag}] {n_done}/{len(jobs)} videos, {n_crops} crops, {el / 60:.1f} min elapsed, ETA {eta / 60:.1f} min")
    writer.close()
    return pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame(columns=FACE_COLS)


def face_summary(faces: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Crops and videos per split/label, plus the share of frames that contained more than one face."""
    f = faces.merge(split[["vid", "split", "label"]], on="vid")
    g = f.groupby(["split", "label"])
    out = pd.DataFrame(dict(videos=g.vid.nunique(), crops=g.size(), multi_face_frames=g.n_faces.apply(lambda s: (s > 1).mean())))
    sel = split.groupby(["split", "label"]).size().rename("selected_videos")
    return out.join(sel, how="outer").fillna(0).reset_index()


def mark_multiface(split: pd.DataFrame, faces: pd.DataFrame, max_share: float = 0.5) -> pd.DataFrame:
    """Flag videos where more than `max_share` of sampled frames contain 2+ faces. In such DFDC clips
    only one person may be manipulated, so the largest face can carry the wrong label; they are
    excluded (use = False) from training and evaluation. FF++ clips are single-person and kept."""
    share = faces.groupby("vid").n_faces.apply(lambda s: float((s > 1).mean()))
    out = split.copy()
    out["multi_face_share"] = out.vid.map(share)
    out["has_faces"] = out.vid.isin(set(faces.vid))
    out["use"] = out.has_faces & ~((out.multi_face_share > max_share) & (out.dataset == "dfdc"))
    return out


def load_split(roots: list[str]) -> pd.DataFrame:
    """split.csv from NB1, restricted to the videos marked use=True (if that column exists)."""
    sp = pd.read_csv(find_one("split.csv", roots), keep_default_na=False)
    if "use" in sp.columns:
        sp = sp[sp["use"].astype(str).str.lower().isin(["true", "1"])]
    return sp


def load_faces_index(roots: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """All faces_*.csv and *.pack found under the given roots (default: Kaggle input + working dir)."""
    roots = roots or [INPUT_ROOT, WORK]
    csvs, packs = [], {}
    for r in roots:
        csvs += glob.glob(os.path.join(r, "**", "faces_*.csv"), recursive=True)
        for p in glob.glob(os.path.join(r, "**", "*.pack"), recursive=True):
            packs.setdefault(os.path.basename(p), p)
    if not csvs:
        raise FileNotFoundError("no faces_*.csv found - attach the NB1 output")
    faces = pd.concat([pd.read_csv(p) for p in sorted(set(csvs))], ignore_index=True)
    faces = faces.drop_duplicates(["vid", "frame"])
    missing = set(faces.pack) - set(packs)
    if missing:
        raise FileNotFoundError(f"{len(missing)} pack files referenced but not found, e.g. {sorted(missing)[:3]}")
    return faces, packs


# ======================================================================================
# 4. Identity clustering and the identity-disjoint split (Sec. 3.2)
# ======================================================================================
class FaceEmbedder:
    """FaceNet (InceptionResnetV1, VGGFace2 weights). Install with `pip install facenet-pytorch --no-deps`
    (a normal install downgrades PyTorch)."""

    def __init__(self, device: str = "cuda:0"):
        import torch
        from facenet_pytorch import InceptionResnetV1
        self.torch = torch
        self.device = device
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def __call__(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        x = np.stack([c[:, :, ::-1] for c in crops_bgr]).astype(np.float32)
        x = (x - 127.5) / 128.0
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
        with torch.no_grad():
            e = self.net(x).cpu().numpy()
        return e / np.linalg.norm(e, axis=1, keepdims=True)


def embed_identities(reals: pd.DataFrame, detector: FaceDetector, embedder: FaceEmbedder,
                     positions=(0.25, 0.5, 0.75), pool=None) -> pd.DataFrame:
    """One identity embedding per real video: mean FaceNet embedding of the largest face at 3 time points."""
    t0 = time.time()
    jobs = [(r.vid, r.path) for r in reals.itertuples()]
    out = []

    for c0 in range(0, len(jobs), 32):
        part = jobs[c0:c0 + 32]
        res = (pool.imap(_decode_positions, [(v, p, positions) for v, p in part]) if pool is not None
               else map(_decode_positions, [(v, p, positions) for v, p in part]))
        for vid, frames in res:
            if not frames:
                continue
            crops = []
            for fr, faces in zip(frames, detector(frames)):
                f = pick_face(faces)
                if f is not None:
                    crops.append(square_crop(fr, f["box"], margin=0.2, size1=160, size2=160)[0])
            if crops:
                e = embedder(crops).mean(0)
                out.append((vid, e / np.linalg.norm(e)))
        if (c0 // 32) % 10 == 0:
            log(f"embedded {min(c0 + 32, len(jobs))}/{len(jobs)} real videos ({(time.time() - t0) / 60:.1f} min)")
    return pd.DataFrame({"vid": [v for v, _ in out], "emb": [e for _, e in out]})


def _decode_positions(job):
    vid, path, positions = job
    try:
        n = video_info(path)["n_frames"]
        idx = sorted({min(n - 1, max(0, int(p * n))) for p in positions})
        frames, _ = read_frames(path, idx)
        return vid, frames
    except Exception:  # noqa: BLE001
        return vid, []


def cluster_identities(emb: np.ndarray, threshold: float = 0.45) -> np.ndarray:
    """Single-linkage identity groups: two real videos are joined whenever their FaceNet embeddings are
    closer than `threshold` (cosine distance), and groups are the connected components. This guarantees
    that every pair of videos in different groups - hence in different splits - is at least `threshold`
    apart, which is what the identity-disjoint split needs. (Average linkage, used in v0.1, does not.)"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    E = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    rows, cols = [], []
    for i0 in range(0, len(E), 2048):  # blockwise, so memory stays small for thousands of videos
        d = 1.0 - E[i0:i0 + 2048] @ E.T
        r, c = np.nonzero(d < threshold)
        rows.append(r + i0)
        cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = csr_matrix((np.ones(len(r), np.int8), (r, c)), shape=(len(E), len(E)))
    return connected_components(g, directed=False)[1]


def threshold_scan(emb: np.ndarray, thresholds=(0.30, 0.35, 0.40, 0.45, 0.50, 0.55)) -> pd.DataFrame:
    """Number of identity groups and the share of videos in the largest group, per threshold.
    A higher threshold is safer against leakage but chains different people into one giant group."""
    rows = []
    for t in thresholds:
        lab = cluster_identities(emb, t)
        sizes = np.bincount(lab)
        rows.append(dict(threshold=t, groups=len(sizes), largest=int(sizes.max()),
                         largest_share=float(sizes.max() / len(lab)), singletons=int((sizes == 1).sum())))
    return pd.DataFrame(rows)


def choose_threshold(scan: pd.DataFrame, max_share: float = 0.15) -> float:
    """Largest threshold whose biggest group holds at most `max_share` of the real videos (so the
    70:15:15 split stays achievable)."""
    ok = scan[scan.largest_share <= max_share]
    return float(ok.threshold.max()) if len(ok) else float(scan.threshold.min())


def assign_cluster_splits(cluster_sizes: dict, fractions=(0.70, 0.15, 0.15), seed: int = SEED,
                          names=("train", "val", "test")) -> dict:
    """Greedy: clusters in random order go to the split furthest below its target share of real videos."""
    rng = random.Random(seed)
    cl = list(cluster_sizes)
    rng.shuffle(cl)
    cl.sort(key=lambda c: -cluster_sizes[c])  # place big clusters first, ties stay shuffled
    total = sum(cluster_sizes.values())
    have = {n: 0 for n in names}
    out = {}
    for c in cl:
        deficit = {n: fractions[i] * total - have[n] for i, n in enumerate(names)}
        n = max(deficit, key=deficit.get)
        out[c] = n
        have[n] += cluster_sizes[c]
    return out


def leakage_audit(emb_df: pd.DataFrame, split_of_vid: dict, threshold: float | None = None) -> pd.DataFrame:
    """For every val/test real video: cosine distance to the nearest *training* real video.
    With single-linkage groups, min_dist >= threshold by construction (n_below_threshold = 0)."""
    E = np.stack(emb_df.emb.values)
    sp = emb_df.vid.map(split_of_vid).values
    tr = E[sp == "train"]
    rows = []
    for s in ("val", "test"):
        X = E[sp == s]
        if len(X) and len(tr):
            d = 1 - (X @ tr.T).max(1)
            row = dict(split=s, n=len(X), min_dist=float(d.min()), p05=float(np.percentile(d, 5)),
                       median=float(np.median(d)))
            if threshold is not None:
                row["n_below_threshold"] = int((d < threshold).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def build_split(manifest: pd.DataFrame, cluster_of_real: dict, split_of_cluster: dict,
                n_real=dict(train=1050, val=225, test=225), fakes_per_real=dict(train=1, val=4, test=4),
                seed: int = SEED) -> pd.DataFrame:
    """Select videos: per split, n_real reals drawn round-robin across identity clusters (diversity),
    then fakes made from those reals (1 per real for a balanced train set, 4 per real for the
    natural ~1:4 prior in val/test, Sec. 3.3). Every fake follows its original into the same split."""
    rng = random.Random(seed)
    fakes_of = defaultdict(list)
    for r in manifest[manifest.label == 1].itertuples():
        if r.original:
            fakes_of[r.original].append(r.vid)
    reals = manifest[(manifest.label == 0) & manifest.vid.isin(cluster_of_real)]
    sel = []
    for split in n_real:
        need_f = fakes_per_real[split]
        cand = defaultdict(list)
        for v in reals.vid:
            c = cluster_of_real[v]
            if split_of_cluster.get(c) == split and len(fakes_of[v]) >= min(need_f, 1):
                cand[c].append(v)
        # prefer reals with enough fakes, then round-robin over clusters
        for c in cand:
            rng.shuffle(cand[c])
            cand[c].sort(key=lambda v: len(fakes_of[v]) < need_f)
        order = list(cand)
        rng.shuffle(order)
        chosen = []
        while len(chosen) < n_real[split] and any(cand[c] for c in order):
            for c in order:
                if cand[c] and len(chosen) < n_real[split]:
                    chosen.append(cand[c].pop(0))
        if len(chosen) < n_real[split]:
            log(f"WARNING: split {split}: only {len(chosen)} eligible reals (wanted {n_real[split]})")
        spare = []
        for v in chosen:
            sel.append((v, split))
            fk = list(fakes_of[v])
            rng.shuffle(fk)
            sel += [(f, split) for f in fk[:need_f]]
            spare += fk[need_f:]
        # Top up to need_f x reals when some reals have fewer fakes: first spare fakes of the chosen
        # reals, then fakes of unchosen reals from the SAME split's identity groups (identity-safe).
        short = need_f * len(chosen) - sum(1 for _, sp_ in sel if sp_ == split) + len(chosen)
        if short > 0 and need_f > 1:
            extra = list(spare)
            rng.shuffle(extra)
            others = [v for c in order for v in cand[c]]  # unchosen reals of this split
            rng.shuffle(others)
            for v in others:
                extra += fakes_of[v]
            sel += [(f, split) for f in extra[:short]]
            if short > len(extra):
                log(f"WARNING: split {split}: {short - len(extra)} fakes short of the 1:{need_f} prior")
    s = pd.DataFrame(sel, columns=["vid", "split"])
    out = manifest.merge(s, on="vid")
    out["cluster"] = out.apply(lambda r: cluster_of_real.get(r.vid if r.label == 0 else r.original, -1), axis=1)
    return out.reset_index(drop=True)


# ======================================================================================
# 5. Normalisation, augmentation, datasets
# ======================================================================================
def compute_channel_stats(faces: pd.DataFrame, packs: dict, n: int = 4000, seed: int = SEED) -> dict:
    """Channel mean/std of the training partition, eq. (3.1). Values in [0, 1], RGB order."""
    reader = PackReader(packs)
    sub = faces.sample(min(n, len(faces)), random_state=seed)
    s, s2, cnt = np.zeros(3), np.zeros(3), 0
    for r in sub.itertuples():
        x = reader.read(r.pack, r.member).astype(np.float64) / 255.0
        s += x.reshape(-1, 3).sum(0)
        s2 += (x.reshape(-1, 3) ** 2).sum(0)
        cnt += x.shape[0] * x.shape[1]
    mean = s / cnt
    std = np.sqrt(s2 / cnt - mean ** 2)
    return dict(mean=mean.round(5).tolist(), std=std.round(5).tolist(), n_images=len(sub))


def _try(ctor, new_kwargs: dict, old_kwargs: dict):
    try:
        return ctor(**new_kwargs)
    except TypeError:
        return ctor(**old_kwargs)


def build_transforms(train: bool, mean, std):
    """Sec. 3.3 photometric augmentation, each operation with p = 0.5, then normalisation (eq. 3.1).
    Written to work with albumentations 1.x and 2.x."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    norm = [A.Normalize(mean=mean, std=std, max_pixel_value=255.0), ToTensorV2()]
    if not train:
        return A.Compose(norm)
    p = 0.5
    ops = [
        A.HorizontalFlip(p=p),
        _try(A.GaussNoise, dict(std_range=(0.012, 0.03), p=p), dict(var_limit=(10.0, 60.0), p=p)),
        A.ISONoise(p=p),
        A.MotionBlur(blur_limit=(3, 7), p=p),
        _try(A.GaussianBlur, dict(blur_limit=(3, 7), p=p), dict(blur_limit=(3, 7), p=p)),
        A.RandomBrightnessContrast(p=p),
        A.HueSaturationValue(p=p),
        A.Sharpen(p=p),
        _try(A.ImageCompression, dict(quality_range=(40, 90), p=p), dict(quality_lower=40, quality_upper=90, p=p)),
    ]
    return A.Compose(ops + norm)


def frame_items(faces: pd.DataFrame, labels: dict, per_video: int | None, seed: int) -> pd.DataFrame:
    """Rows to use this epoch: `per_video` random frames of each video (all frames if None)."""
    if per_video is None:
        sub = faces
    else:
        rng = np.random.default_rng(seed)
        sub = (faces.assign(_r=rng.random(len(faces))).sort_values("_r")
               .groupby("vid", sort=False).head(per_video).drop(columns="_r"))
    sub = sub.assign(label=sub.vid.map(labels).astype(np.float32))
    return sub.reset_index(drop=True)


class FaceDataset:
    """torch Dataset over pack-stored face crops."""

    def __init__(self, items: pd.DataFrame, packs: dict, transform):
        self.items, self.reader, self.tf = items, PackReader(packs), transform
        self.pack = items.pack.values
        self.member = items.member.values
        self.label = items.label.values.astype(np.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img = self.reader.read(self.pack[i], self.member[i])
        return self.tf(image=img)["image"], self.label[i], i


# ======================================================================================
# 6. Model (Sec. 3.4.1 - 3.4.3)
# ======================================================================================
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


try:  # model classes live at module level so pruned models can be pickled (torch-pruning state)
    if os.environ.get("DFD_NO_TORCH") == "1":  # set by the `bench` command: keep PyTorch out of the memory figure
        raise ImportError
    import torch as _torch_mod
    import torch.nn as _nn
except ImportError:  # e.g. benchmarking ONNX files on a laptop without PyTorch
    _torch_mod = _nn = None

if _nn is not None:
    class TimmFeatures(_nn.Module):
        """timm backbone returning its final feature maps."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m.forward_features(x)

    class WSDANDetector(_nn.Module):
        """Backbone F_theta -> attention f_phi (1x1 conv + BN + ReLU, eq. 3.3) -> bilinear attention
        pooling (eq. 3.4) -> [BatchNorm1d, no affine] -> single linear layer (eq. 3.5).

        The descriptors are NOT passed through WS-DAN's signed square root / L2 normalisation, so the
        head stays linear in p and Grad-CAM Lite (eq. 3.13) is exact. The optional BatchNorm1d is a
        fixed per-feature scale and shift at inference and is folded into the head weights by
        effective_head()."""

        def __init__(self, name: str, M: int = 32, pretrained: bool = True, head_bn: bool = True):
            super().__init__()
            nn = _nn
            self.name, self.M = name, M
            self.backbone, self.N = make_backbone(name, pretrained)
            self.attn = nn.Sequential(nn.Conv2d(self.N, M, 1, bias=False), nn.BatchNorm2d(M), nn.ReLU(inplace=True))
            self.head_bn = nn.BatchNorm1d(M * self.N, affine=False) if head_bn else nn.Identity()
            self.head = nn.Linear(M * self.N, 1)
            self.register_buffer("centers", _torch_mod.zeros(2, M * self.N))  # centre loss, one per class

        def pool(self, Fm, A):
            B, N, H, W = Fm.shape
            p = _torch_mod.bmm(A.flatten(2), Fm.flatten(2).transpose(1, 2)) / (H * W)  # [B, M, N], eq. 3.4
            return p.flatten(1)

        def forward(self, x, return_all: bool = False):
            Fm = self.backbone(x)
            A = self.attn(Fm)
            p = self.pool(Fm.float(), A.float())
            z = self.head(self.head_bn(p)).squeeze(1)  # logit z_1; P(fake) = sigmoid(z)
            return (z, p, A, Fm) if return_all else z

        @_torch_mod.no_grad()
        def effective_head(self):
            """Head weights w_{k,n} [M, N] and bias after folding the inference-time BatchNorm1d."""
            w = self.head.weight[0].clone()
            b = self.head.bias[0].clone()
            if isinstance(self.head_bn, _nn.BatchNorm1d):
                inv = 1.0 / _torch_mod.sqrt(self.head_bn.running_var + self.head_bn.eps)
                b = b - (w * self.head_bn.running_mean * inv).sum()
                w = w * inv
            return w.view(self.M, self.N), b

        @_torch_mod.no_grad()
        def gradcam_lite(self, Fm, A, sign=None):
            """Closed-form Grad-CAM weights (eq. 3.13) and the map ReLU(sum_k alpha_k A_k).
            The single logit z scores 'fake'; the 'real' class has logit -z, so sign = -1 explains a real
            decision. sign=None explains each sample's predicted class."""
            w, b = self.effective_head()
            H, W = Fm.shape[-2:]
            Fbar = Fm.float().mean((2, 3))
            alpha = (Fbar @ w.t()) / (H * W)  # [B, M], class 'fake'
            if sign is None:
                p = self.pool(Fm.float(), A.float())
                sign = _torch_mod.where(p @ w.reshape(-1) + b >= 0, 1.0, -1.0)
            alpha = alpha * _torch_mod.as_tensor(sign, dtype=alpha.dtype, device=alpha.device).reshape(-1, 1)
            cam = _torch_mod.relu((alpha[:, :, None, None] * A.float()).sum(1))
            return alpha, cam


def make_backbone(name: str, pretrained: bool = True):
    """Returns (module mapping image -> feature maps F [B, N, H, W], N)."""
    torch, nn, _ = _torch()
    if name not in BACKBONES:
        raise KeyError(f"unknown backbone {name}; choose from {list(BACKBONES)}")
    if name == "shufflenetv2":
        import torchvision
        w = torchvision.models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.shufflenet_v2_x1_0(weights=w)
        return nn.Sequential(m.conv1, m.maxpool, m.stage2, m.stage3, m.stage4, m.conv5), 1024
    import timm
    m = timm.create_model(BACKBONES[name]["timm"], pretrained=pretrained, num_classes=0, global_pool="")
    return TimmFeatures(m), m.num_features


def build_model(name: str, M: int = 32, pretrained: bool = True, head_bn: bool = True):
    return WSDANDetector(name, M, pretrained, head_bn)


def batch_augment(images, attention_map, mode: str = "crop", theta: float = 0.5, padding_ratio: float = 0.1):
    """WS-DAN attention cropping / dropping (Hu et al., 2019). attention_map: [B, 1, h, w]."""
    torch, _, F = _torch()
    B, _, H, W = images.shape
    if mode == "crop":
        crops = []
        for i in range(B):
            a = attention_map[i:i + 1]
            a = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
            mask = a[0, 0] >= theta * a.max()
            nz = torch.nonzero(mask, as_tuple=False)
            if len(nz) == 0:
                crops.append(images[i:i + 1])
                continue
            y0, x0 = nz.min(0).values.tolist()
            y1, x1 = nz.max(0).values.tolist()
            y0 = max(int(y0 - padding_ratio * H), 0)
            x0 = max(int(x0 - padding_ratio * W), 0)
            y1 = min(int(y1 + padding_ratio * H), H)
            x1 = min(int(x1 + padding_ratio * W), W)
            crops.append(F.interpolate(images[i:i + 1, :, y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)], size=(H, W),
                                       mode="bilinear", align_corners=False))
        return torch.cat(crops, 0)
    if mode == "drop":
        a = F.interpolate(attention_map, size=(H, W), mode="bilinear", align_corners=False)
        amax = a.flatten(1).max(1).values.view(B, 1, 1, 1)
        keep = (a < theta * amax).float()
        return images * keep
    raise ValueError(mode)


def sample_attention(A):
    """Pick one attention map per image for cropping and one for dropping, with probability
    proportional to sqrt(mean activation) (WS-DAN)."""
    torch, _, _ = _torch()
    B, M = A.shape[:2]
    w = torch.sqrt(A.detach().float().mean((2, 3)) + 1e-12)
    w = w / w.sum(1, keepdim=True)
    idx = torch.multinomial(w, 2, replacement=False) if M > 1 else torch.zeros(B, 2, dtype=torch.long, device=A.device)
    ar = torch.arange(B, device=A.device)
    return A[ar, idx[:, 0]].unsqueeze(1).detach(), A[ar, idx[:, 1]].unsqueeze(1).detach()


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def count_flops(model, size: int = 224, device: str = "cpu") -> int:
    """FLOPs per face for one forward pass (PyTorch FlopCounterMode; counts attention matmuls)."""
    torch, _, _ = _torch()
    from torch.utils.flop_counter import FlopCounterMode
    was = model.training
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    model.train(was)
    return int(fc.get_total_flops())


# ======================================================================================
# 7. Training, prediction, metrics
# ======================================================================================
def binary_metrics(y, p, thr: float = 0.5) -> dict:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")
    # F1 of the REAL class (positive = real) and the macro average of both classes
    prec0 = tn / (tn + fn) if tn + fn else 0.0
    rec0 = tn / (tn + fp) if tn + fp else 0.0
    f1_real = 2 * prec0 * rec0 / (prec0 + rec0) if prec0 + rec0 else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return dict(acc=(tp + tn) / max(len(y), 1), precision=prec, recall=rec, f1=f1, f1_real=f1_real,
                f1_macro=(f1 + f1_real) / 2, balanced_acc=(rec + spec) / 2, auc=auc, thr=thr,
                tp=tp, tn=tn, fp=fp, fn=fn, n=len(y))


def best_threshold(y, p, metric: str = "f1_macro") -> float:
    """Decision threshold maximising `metric` on the given (validation) set (Sec. 3.4.5).
    Default is macro-F1: with ~4 fakes per real, plain F1 of the fake class is maximised by calling
    everything fake (F1 = 0.89 for an 80% fake set), so it cannot select a meaningful threshold."""
    p = np.asarray(p, float)
    cands = np.unique(p)  # exact values (rounding can merge near-identical scores and hide the best cut)
    if len(cands) > 400:
        cands = np.unique(np.quantile(cands, np.linspace(0, 1, 401), method="nearest"))
    return float(max(cands, key=lambda t: binary_metrics(y, p, t)[metric]))


def best_f1_threshold(y, p) -> float:  # kept for backwards compatibility
    return best_threshold(y, p, "f1")


def all_fake_f1(y) -> float:
    """F1 of the trivial detector that calls every video fake - the floor any F1 must beat."""
    y = np.asarray(y).astype(int)
    prec = y.mean() if len(y) else 0.0
    return float(2 * prec / (prec + 1)) if prec else 0.0


def video_level(frame_preds: pd.DataFrame) -> pd.DataFrame:
    """Video decision = mean of its frame probabilities (Sec. 3.4.5)."""
    g = frame_preds.groupby("vid")
    return pd.DataFrame(dict(prob=g.prob.mean(), label=g.label.first(), n_frames=g.size())).reset_index()


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def make_loader(items, packs, transform, batch_size, shuffle, num_workers, seed=SEED, drop_last=False):
    torch, _, _ = _torch()
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        FaceDataset(items, packs, transform), batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
        num_workers=num_workers, pin_memory=_cuda_available(), persistent_workers=False, generator=g,
        worker_init_fn=lambda w: np.random.seed((seed + w) % 2**32))


def predict(model, items: pd.DataFrame, packs: dict, stats: dict, device: str, batch_size: int = 128,
            num_workers: int = 4, amp: bool = True) -> pd.DataFrame:
    """Frame-level logits/probabilities for `items` (columns vid, frame, pack, member, label)."""
    torch, _, _ = _torch()
    model.eval()
    dl = make_loader(items, packs, build_transforms(False, stats["mean"], stats["std"]), batch_size, False,
                     num_workers)
    logits = np.zeros(len(items), np.float32)
    use_amp = amp and device.startswith("cuda")
    with torch.no_grad():
        for x, _, idx in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                z = model(x.to(device, non_blocking=True))
            logits[idx.numpy()] = z.float().cpu().numpy()
    out = items[["vid", "frame", "label"]].copy()
    out["logit"] = logits
    out["prob"] = 1 / (1 + np.exp(-logits))
    return out


def _model_state(model) -> dict:
    """State to save: plain state_dict, plus torch-pruning's structural state for pruned models."""
    st = dict(model=model.state_dict(), pruned_ratio=getattr(model, "pruned_ratio", None))
    if st["pruned_ratio"]:
        import torch_pruning as tp
        st["tp_state"] = tp.state_dict(model)
    return st


def _restore_state(model, ck: dict):
    if ck.get("tp_state") is not None:
        import torch_pruning as tp
        tp.load_state_dict(model, state_dict=ck["tp_state"])
        model.pruned_ratio = ck.get("pruned_ratio")
    else:
        model.load_state_dict(ck["model"])
    return model


def kd_loss(z_s, z_t, y, T: float, lam: float):
    """Eq. (3.7) for one logit: (1-lambda) BCE(y, sigma(z_S)) + lambda T^2 KL(Bern(sigma(z_T/T)) || Bern(sigma(z_S/T)))."""
    torch, _, F = _torch()
    ce = F.binary_cross_entropy_with_logits(z_s, y)
    ls_p, ls_n = F.logsigmoid(z_s / T), F.logsigmoid(-z_s / T)
    lt_p, lt_n = F.logsigmoid(z_t / T), F.logsigmoid(-z_t / T)
    pt = torch.sigmoid(z_t / T)
    kl = (pt * (lt_p - ls_p) + (1 - pt) * (lt_n - ls_n)).mean()
    return (1 - lam) * ce + lam * T * T * kl


def train_detector(name: str, faces: pd.DataFrame, packs: dict, split: pd.DataFrame, stats: dict,
                   out_dir: str, device: str = "cuda:0", cfg: dict | None = None, model=None,
                   teacher_z: pd.Series | None = None, meta: dict | None = None) -> dict:
    """Train one detector with the WS-DAN procedure of Algorithm 1: raw + attention-crop +
    attention-drop views, BCE on each, centre loss on the descriptors, AdamW (backbone / head
    learning rates), cosine decay, AMP, early stopping on validation video AUC.
    - model: start from this (already built / loaded / pruned) model instead of ImageNet weights.
    - teacher_z: Series indexed by (vid, frame) with the teacher logit z_T; the raw view then uses the
      distillation loss of eq. (3.7) with cfg['kd_T'], cfg['kd_lambda'] (crop/drop views keep BCE).
    Resumes from out_dir/last.pt if present. Returns a summary dict."""
    torch, nn, F = _torch()
    import warnings
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()` before")
    cfg = {**DEFAULT_TRAIN_CFG, **(cfg or {})}
    seed_everything(cfg["seed"])
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    labels = dict(zip(split.vid, split.label))
    sp = dict(zip(split.vid, split.split))
    f_tr = faces[faces.vid.map(sp) == "train"]
    f_va = faces[faces.vid.map(sp) == "val"]
    log(f"[{name}] train videos {f_tr.vid.nunique()} ({len(f_tr)} crops), val videos {f_va.vid.nunique()}")

    if model is None:
        model = build_model(name, cfg["M"], cfg["pretrained"], cfg["head_bn"])
    last_path, best_path = os.path.join(out_dir, "last.pt"), os.path.join(out_dir, "best.pt")
    resume = torch.load(last_path, map_location="cpu", weights_only=False) if os.path.exists(last_path) else None
    if resume is not None:
        model = _restore_state(model, resume)
    model = model.to(device)
    kd = teacher_z is not None
    if kd:
        missing = ~f_tr.set_index(["vid", "frame"]).index.isin(teacher_z.index)
        if missing.any():
            raise ValueError(f"teacher logits missing for {int(missing.sum())} training frames")
        log(f"[{name}] distillation: T={cfg['kd_T']} lambda={cfg['kd_lambda']}")
    meta = dict(meta or {})
    head_params = list(model.attn.parameters()) + list(model.head.parameters())
    opt = torch.optim.AdamW([
        dict(params=model.backbone.parameters(), lr=cfg["lr_backbone"]),
        dict(params=head_params, lr=cfg["lr_head"]),
    ], weight_decay=cfg["weight_decay"])
    steps_per_epoch = max(1, (f_tr.vid.nunique() * cfg["frames_per_video"]) // cfg["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * steps_per_epoch)
    use_amp = cfg["amp"] and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    bce = nn.BCEWithLogitsLoss()
    tf_train = build_transforms(True, stats["mean"], stats["std"])
    va_items = frame_items(f_va, labels, cfg["val_frames_per_video"], seed=cfg["seed"])

    start_ep, best_auc, best_ep, bad, history = 0, -1.0, -1, 0, []
    if resume is not None:
        ck = resume
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_ep, best_auc, best_ep, bad, history = ck["epoch"] + 1, ck["best_auc"], ck["best_ep"], ck["bad"], ck["history"]
        log(f"[{name}] resumed at epoch {start_ep} (best AUC {best_auc:.4f} @ {best_ep})")

    for ep in range(start_ep, cfg["epochs"]):
        if bad >= cfg["patience"]:
            break
        if cfg["max_hours"] and (time.time() - t_start) / 3600 > cfg["max_hours"]:
            log(f"[{name}] max_hours reached; stopping (resume later from last.pt)")
            break
        model.train()
        items = frame_items(f_tr, labels, cfg["frames_per_video"], seed=cfg["seed"] + ep)
        zt_all = (torch.tensor(teacher_z.reindex(pd.MultiIndex.from_frame(items[["vid", "frame"]])).values,
                               dtype=torch.float32) if kd else None)
        dl = make_loader(items, packs, tf_train, cfg["batch_size"], True, cfg["num_workers"],
                         seed=cfg["seed"] + ep, drop_last=True)
        t0, tot, n = time.time(), 0.0, 0
        for x, y, idx in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                z, p, A, _ = model(x, return_all=True)
                # centre loss on L2-normalised descriptors (the head itself sees raw descriptors)
                pn = F.normalize(p.float(), dim=1)
                yc = y.long()
                c = model.centers[yc]
                l_center = ((pn - c) ** 2).sum(1).mean()
                with torch.no_grad():
                    for k in (0, 1):
                        mk = yc == k
                        if mk.any():
                            model.centers[k] += cfg["beta"] * (pn[mk].mean(0) - model.centers[k])
                a_crop, a_drop = sample_attention(A)
                with torch.no_grad():
                    x_crop = batch_augment(x, a_crop, "crop", cfg["theta_c"])
                    x_drop = batch_augment(x, a_drop, "drop", cfg["theta_d"])
                z_crop = model(x_crop)
                z_drop = model(x_drop)
                l_raw = (kd_loss(z.float(), zt_all[idx].to(device), y, cfg["kd_T"], cfg["kd_lambda"]) if kd
                         else bce(z.float(), y))
                loss = (l_raw + bce(z_crop.float(), y) + bce(z_drop.float(), y)) / 3 \
                    + cfg["center_weight"] * l_center
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        # validation at video level
        pv = video_level(predict(model, va_items, packs, stats, device, num_workers=cfg["num_workers"],
                                 amp=cfg["amp"]))
        m = binary_metrics(pv.label, pv.prob)
        rec = dict(epoch=ep, loss=tot / max(n, 1), val_auc=m["auc"], val_f1=m["f1"], val_acc=m["acc"],
                   minutes=(time.time() - t0) / 60)
        history.append(rec)
        log(f"[{name}] ep {ep:02d} loss {rec['loss']:.4f} val AUC {m['auc']:.4f} F1 {m['f1']:.4f} "
            f"({rec['minutes']:.1f} min)")
        if m["auc"] > best_auc:
            best_auc, best_ep, bad = m["auc"], ep, 0
            torch.save(dict(**_model_state(model), name=name, cfg=cfg, stats=stats, epoch=ep, meta=meta), best_path)
        else:
            bad += 1
        torch.save(dict(**_model_state(model), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best_auc=best_auc, best_ep=best_ep, bad=bad,
                        history=history), last_path)
        pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    finished = bad >= cfg["patience"] or (history and history[-1]["epoch"] == cfg["epochs"] - 1)
    return dict(name=name, best_val_auc=best_auc, best_epoch=best_ep, epochs_run=len(history),
                finished=bool(finished), hours=(time.time() - t_start) / 3600)


def load_detector(path: str, device: str = "cpu"):
    torch, _, _ = _torch()
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(ck["name"], cfg["M"], pretrained=False, head_bn=cfg["head_bn"])
    model = _restore_state(model, ck)
    return model.to(device).eval(), ck


def predict_splits(model, faces, packs, split, stats, device, splits=("val", "test", "ffpp_test"),
                   num_workers=4) -> pd.DataFrame:
    """Frame-level predictions on every frame of the requested splits (for NB3 ensembling)."""
    labels = dict(zip(split.vid, split.label))
    sp = dict(zip(split.vid, split.split))
    outs = []
    for s in splits:
        f = faces[faces.vid.map(sp) == s]
        if len(f):
            o = predict(model, frame_items(f, labels, None, 0), packs, stats, device, num_workers=num_workers)
            o["split"] = s
            outs.append(o)
    return pd.concat(outs, ignore_index=True)


def screening_row(name: str, model, preds: pd.DataFrame, ckpt_path: str) -> dict:
    """One row of the Sec. 3.4.4 screening table (detection on validation + size/compute)."""
    v = video_level(preds[preds.split == "val"])
    m05 = binary_metrics(v.label, v.prob, 0.5)
    thr = best_threshold(v.label, v.prob, "f1_macro")
    mb = binary_metrics(v.label, v.prob, thr)
    return dict(backbone=name, code=BACKBONES[name]["code"], family=BACKBONES[name]["family"],
                val_auc=m05["auc"], val_acc=m05["acc"], val_f1_at_0_5=m05["f1"],
                val_f1_macro_best=mb["f1_macro"], val_bal_acc_best=mb["balanced_acc"], val_f1_best=mb["f1"],
                best_thr=thr, val_all_fake_f1=all_fake_f1(v.label), val_videos=len(v),
                params_M=count_params(model) / 1e6, gflops=count_flops(model) / 1e9,
                ckpt_MB=os.path.getsize(ckpt_path) / 1e6)


def select_ensemble(screen: pd.DataFrame, k: int = 3, score: str = "val_f1_macro_best") -> list[str]:
    """Top-k by validation macro-F1 with at least one conv (B1-B3) and one attention (B4-B5) member (Sec. 3.4.4)."""
    s = screen.sort_values(score, ascending=False).reset_index(drop=True)
    top = list(s.backbone[:k])
    fam = dict(zip(s.backbone, s.family))
    for need in ("conv", "attention"):
        if not any(fam[b] == need for b in top):
            other = "attention" if need == "conv" else "conv"
            best_missing = next(b for b in s.backbone if fam[b] == need)
            worst_over = [b for b in top if fam[b] == other][-1]
            top[top.index(worst_over)] = best_missing
    return top


def ffpp_by_method(frame_preds: pd.DataFrame, split: pd.DataFrame, thr: float) -> pd.DataFrame:
    """FF++ cross-dataset results per manipulation method (each method's fakes vs all FF++ reals)."""
    v = video_level(frame_preds[frame_preds.split == "ffpp_test"])
    v["method"] = v.vid.map(dict(zip(split.vid, split.method)))
    real = v[v.label == 0]
    rows = []
    for m in FFPP_METHODS:
        sub = pd.concat([real, v[v.method == m]])
        if (sub.label == 1).any():
            r = binary_metrics(sub.label, sub.prob, thr)
            rows.append(dict(method=m, auc=r["auc"], recall=r["recall"], f1_macro=r["f1_macro"], n_fake=int((sub.label == 1).sum())))
    return pd.DataFrame(rows)


def evaluate(frame_preds: pd.DataFrame, name: str, thr: float | None = None,
             splits=("val", "test", "ffpp_test")) -> pd.DataFrame:
    """Video-level metrics per split. The threshold is chosen on validation (macro-F1) unless given."""
    if thr is None:
        v = video_level(frame_preds[frame_preds.split == "val"])
        thr = best_threshold(v.label, v.prob, "f1_macro")
    rows = []
    for s in splits:
        f = frame_preds[frame_preds.split == s]
        if len(f):
            v = video_level(f)
            r = binary_metrics(v.label, v.prob, thr)
            rows.append(dict(model=name, split=s, **{k: r[k] for k in ("auc", "f1_macro", "balanced_acc", "acc",
                                                                       "precision", "recall", "f1", "thr", "n")}))
    return pd.DataFrame(rows)


# ======================================================================================
# 8. Ensemble teacher (Sec. 3.4.5)
# ======================================================================================
def simplex_grid(k: int, step: float = 0.05) -> np.ndarray:
    """All weight vectors of length k on a `step` grid with w >= 0 and sum(w) = 1."""
    n = int(round(1 / step))
    out = []

    def rec(prefix, left, depth):
        if depth == k - 1:
            out.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i, depth + 1)
    rec([], n, 0)
    return np.array(out, float) / n


def align_members(member_preds: dict) -> pd.DataFrame:
    """One frame table with a probability column per member (frames present in every member)."""
    out = None
    for m, df in member_preds.items():
        d = df[["vid", "frame", "split", "label", "prob"]].rename(columns={"prob": m})
        out = d if out is None else out.merge(d.drop(columns="label"), on=["vid", "frame", "split"])
    return out


def fit_ensemble_weights(aligned: pd.DataFrame, members: list[str], step: float = 0.05,
                         metric: str = "auc") -> tuple[np.ndarray, pd.DataFrame]:
    """Constrained grid search of the soft-voting weights (eq. 3.6) on the validation partition.
    Video probability = mean of frame probabilities, which is linear in the weights, so each grid point
    is scored from per-video member means."""
    va = aligned[aligned.split == "val"].groupby("vid").agg({**{m: "mean" for m in members}, "label": "first"})
    P, y = va[members].values, va.label.values
    rows = []
    for w in simplex_grid(len(members), step):
        p = P @ w
        r = binary_metrics(y, p, best_threshold(y, p, "f1_macro")) if metric != "auc" else None
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        rows.append(dict(**{f"w_{m}": wi for m, wi in zip(members, w)},
                         val_auc=binary_metrics(y, p)["auc"],
                         val_logloss=float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
                         **({"val_f1_macro": r["f1_macro"]} if r else {})))
    tab = pd.DataFrame(rows)
    key = "val_auc" if metric == "auc" else "val_f1_macro"
    # ties on the main metric are broken by the lower validation log-loss
    best = tab.sort_values([key, "val_logloss"], ascending=[False, True]).iloc[0]
    return np.array([best[f"w_{m}"] for m in members]), tab


def ensemble_frames(aligned: pd.DataFrame, members: list[str], w) -> pd.DataFrame:
    p = np.clip(aligned[members].values @ np.asarray(w, float), 1e-6, 1 - 1e-6)
    out = aligned[["vid", "frame", "split", "label"]].copy()
    out["prob"] = p
    out["logit"] = np.log(p / (1 - p))  # z_T used by distillation
    return out


# ======================================================================================
# 9. Compression: pruning (Sec. 3.4.7), ONNX export, INT8 PTQ (Sec. 3.4.8), CPU benchmark (Sec. 3.6.2)
# ======================================================================================
def last_backbone_conv(model):
    """The last Conv2d actually executed by the backbone (its output channels index w_{k,n})."""
    torch, nn, _ = _torch()
    order = []
    hooks = [m.register_forward_hook(lambda mod, i, o: order.append(mod))
             for m in model.backbone.modules() if isinstance(m, nn.Conv2d)]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, 224, 224, device=next(model.parameters()).device))
    model.train(was)
    for h in hooks:
        h.remove()
    return order[-1]


def prune_detector(model, ratio: float, round_to: int | None = 8):
    """Layer-wise L1-norm structured filter pruning (eqs. 3.8-3.9) with torch-pruning. The attention
    module, the head and the last backbone conv are kept, so Grad-CAM Lite stays exact.
    round_to=8 keeps every pruned layer's channel count a multiple of 8. Without it, odd channel counts
    defeat the CPU's vectorised kernels: in our test EfficientNet-Lite0 pruned at rho = 0.3 ran 8.4 ms vs
    5.9 ms unpruned (slower!), against 3.3 ms with rounding."""
    torch, _, _ = _torch()
    import torch_pruning as tp
    if model.name == "shufflenetv2":
        raise NotImplementedError("torch-pruning cannot trace ShuffleNetV2's channel shuffle; "
                                  "use MobileNetV3-Small or EfficientNet-Lite0 as the student")
    model = model.cpu().eval()
    ignored = [model.attn, model.head, model.head_bn, last_backbone_conv(model)]
    pruner = tp.pruner.MagnitudePruner(model, torch.randn(1, 3, 224, 224),
                                       importance=tp.importance.MagnitudeImportance(p=1),
                                       pruning_ratio=ratio, global_pruning=False, ignored_layers=ignored,
                                       round_to=round_to)
    pruner.step()
    model.pruned_ratio = ratio
    return model


def export_onnx(model, path: str, size: int = 224):
    """ONNX graph with three outputs - logit z, channel means F_bar [B, N], attention maps A [B, M, h, w] -
    so Grad-CAM Lite (eq. 3.13) and feature attribution (eq. 3.17) run on the deployed model."""
    torch, nn, _ = _torch()

    class Wrap(nn.Module):
        """Deployed graph: the inference-time BatchNorm1d is folded into one linear head (w_eff, b_eff)."""

        def __init__(self, m):
            super().__init__()
            self.backbone, self.attn = m.backbone, m.attn
            w, b = m.effective_head()
            self.register_buffer("w", w.reshape(-1, 1).clone())
            self.register_buffer("b", b.reshape(1).clone())

        def forward(self, x):
            Fm = self.backbone(x)
            A = self.attn(Fm)
            B, N, H, W = Fm.shape
            p = torch.bmm(A.flatten(2), Fm.flatten(2).transpose(1, 2)) / (H * W)
            z = (p.reshape(B, -1) @ self.w).reshape(B) + self.b
            return z, Fm.mean((2, 3)), A

    m = Wrap(model.cpu().eval()).eval()
    x = torch.randn(1, 3, size, size)
    kw = dict(input_names=["x"], output_names=["z", "Fbar", "A"], opset_version=17,
              dynamic_axes={"x": {0: "b"}, "z": {0: "b"}, "Fbar": {0: "b"}, "A": {0: "b"}})
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        torch.onnx.export(m, x, path, dynamo=False, **kw)
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(m, x, path, **kw)
    w, b = model.effective_head()
    np.savez(path.replace(".onnx", "_head.npz"), w=w.cpu().numpy(), b=float(b))
    return path


def quantize_onnx(fp32_path: str, int8_path: str, calib: np.ndarray, per_channel: bool = True) -> str:
    """Static post-training INT8 quantisation (eqs. 3.10-3.11): asymmetric UINT8 activations with scale and
    zero-point from the calibration set, symmetric per-channel INT8 weights, QDQ format (ONNX Runtime)."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    src = fp32_path
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        pre = fp32_path.replace(".onnx", "_pre.onnx")
        quant_pre_process(fp32_path, pre)
        src = pre
    except Exception as e:  # noqa: BLE001
        log(f"quant_pre_process skipped: {e!r}")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib[i:i + 1] for i in range(len(calib)))

        def get_next(self):
            b = next(self.it, None)
            return None if b is None else {"x": b.astype(np.float32)}

    quantize_static(src, int8_path, Reader(), quant_format=QuantFormat.QDQ, per_channel=per_channel,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    return int8_path


def gradcam_lite_np(z, Fbar, A, w, sign=None):
    """Grad-CAM Lite (eq. 3.13) from the outputs of the ONNX / INT8 model: no backward pass.
    w: folded head weights [M, N] (saved next to the ONNX file as *_head.npz). sign as in gradcam_lite."""
    alpha = Fbar @ w.T / (A.shape[2] * A.shape[3])
    if sign is None:
        sign = np.where(np.asarray(z).reshape(-1) >= 0, 1.0, -1.0)
    alpha = alpha * np.asarray(sign, float).reshape(-1, 1)
    return np.maximum((alpha[:, :, None, None] * A).sum(1), 0)


def feature_attribution_np(Fbar, w):
    """Feature-level attribution (eq. 3.17): beta_n = sum_k |w_{k,n}| * F_bar_n, one score per channel."""
    return np.abs(w).sum(0)[None, :] * Fbar


def calibration_batch(faces: pd.DataFrame, packs: dict, stats: dict, n: int = 512, seed: int = SEED) -> np.ndarray:
    """n normalised training crops [n, 3, 224, 224] for INT8 calibration."""
    tf = build_transforms(False, stats["mean"], stats["std"])
    rd = PackReader(packs)
    sub = faces.sample(min(n, len(faces)), random_state=seed)
    return np.stack([tf(image=rd.read(r.pack, r.member))["image"].numpy() for r in sub.itertuples()])


def ort_session(path: str, threads: int = 4):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def onnx_predict(path: str, items: pd.DataFrame, packs: dict, stats: dict, threads: int = 4,
                 batch_size: int = 32, num_workers: int = 2) -> pd.DataFrame:
    """Frame predictions with an ONNX model on CPU (used for the INT8 model S*)."""
    sess = ort_session(path, threads)
    dl = make_loader(items, packs, build_transforms(False, stats["mean"], stats["std"]), batch_size, False,
                     num_workers)
    logits = np.zeros(len(items), np.float32)
    for x, _, idx in dl:
        logits[idx.numpy()] = sess.run(["z"], {"x": x.numpy()})[0].reshape(-1)
    out = items[["vid", "frame", "label"]].copy()
    out["logit"] = logits
    out["prob"] = 1 / (1 + np.exp(-logits))
    return out


def _rapl_energy_uj():
    """Package energy counter (Linux RAPL, the same counters pyRAPL reads); None if unavailable."""
    p = "/sys/class/powercap/intel-rapl:0/energy_uj"
    try:
        with open(p) as f:
            return int(f.read()), int(open("/sys/class/powercap/intel-rapl:0/max_energy_range_uj").read())
    except Exception:  # noqa: BLE001
        return None


def _peak_rss_mb() -> float:
    """Peak resident memory of this process. Linux: VmHWM (reset by exec, unlike ru_maxrss which a child
    inherits from a large parent such as a Jupyter kernel). Windows: peak working set."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1024 ** 2
    except ImportError:
        return float("nan")


def _current_rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 ** 2
    except ImportError:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 2


def bench_onnx(paths: list[str], threads: int = 4, warmup: int = 20, reps: int = 100, size: int = 224) -> dict:
    """Single-frame latency (eq. 3.24: 20 warm-up, R = 100 timed passes), peak resident memory and
    energy per frame. Several paths = an ensemble: one frame goes through every model in turn.
    Run it in a fresh process (CLI `bench`) so the peak-memory figure belongs to this model only."""
    base = _current_rss_mb()
    sess = [ort_session(p, threads) for p in paths]
    x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    for _ in range(warmup):
        for s in sess:
            s.run(None, {"x": x})
    e0 = _rapl_energy_uj()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for s in sess:
            s.run(None, {"x": x})
        t.append((time.perf_counter() - t0) * 1000)
    e1 = _rapl_energy_uj()
    energy = None
    if e0 and e1:
        d = e1[0] - e0[0]
        if d < 0:
            d += e1[1]
        energy = d / 1e6 / reps
    peak = _peak_rss_mb()
    t = np.array(t)
    return dict(models=[os.path.basename(p) for p in paths], threads=threads, latency_ms_mean=float(t.mean()),
                latency_ms_sd=float(t.std(ddof=1)), latency_ms_p95=float(np.percentile(t, 95)),
                peak_rss_MB=float(peak), model_mem_MB=float(max(peak - base, 0.0)), energy_J_per_frame=energy,
                size_MB=float(sum(os.path.getsize(p) for p in paths) / 1e6))


# ======================================================================================
# 11. Explanation methods (Sec. 3.4.9) and their evaluation (Sec. 3.6.3)
# ======================================================================================
# Conventions: x is a normalised batch [B, 3, 224, 224] on the model's device; `sign` is +1 to explain the
# 'fake' class and -1 for 'real' (the single logit z scores 'fake'; the 'real' logit is -z). Spatial maps are
# returned at input resolution [B, 224, 224], min-max normalised to [0, 1] per image. Every perturbation fills
# removed pixels from a blurred copy of the face (not black), following Gowrisankar and Thing (2024).

def _norm01(m):
    torch, _, _ = _torch()
    f = m.flatten(1)
    lo, hi = f.min(1, keepdim=True).values, f.max(1, keepdim=True).values
    return ((f - lo) / (hi - lo + 1e-12)).view_as(m)


def _up(m, size: int = 224):
    _, _, F = _torch()
    return F.interpolate(m.float().unsqueeze(1) if m.dim() == 3 else m.float(), size=(size, size),
                         mode="bilinear", align_corners=False).squeeze(1)


def blur_batch(x, sigma: float = 10.0):
    """Heavily blurred copy of x - the neutral baseline X_b."""
    import torchvision.transforms.functional as TF
    k = int(2 * round(3 * sigma) + 1)
    return TF.gaussian_blur(x, [k, k], [sigma, sigma])


def _forward_prob(model, x, sign, batch: int = 256, amp: bool = True):
    """P(target class) for a (possibly large) batch, chunked, under AMP on GPU."""
    torch, _, _ = _torch()
    out = []
    sign = torch.as_tensor(sign, dtype=torch.float32, device=x.device).reshape(-1)
    use_amp = amp and x.is_cuda
    for i in range(0, len(x), batch):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            z = model(x[i:i + batch]).float()
        s = sign[i:i + batch] if len(sign) > 1 else sign
        out.append(torch.sigmoid(z * s))
    return torch.cat(out)


def expl_gradcam_lite(model, x, sign):
    """Grad-CAM Lite (eq. 3.13): closed form from one forward pass - no backward pass."""
    torch, _, _ = _torch()
    with torch.no_grad():
        z, p, A, Fm = model(x, return_all=True)
        s = torch.as_tensor(sign, dtype=torch.float32, device=x.device).reshape(-1).expand(len(x))
        _, cam = model.gradcam_lite(Fm, A, s)
    return _norm01(_up(cam))


def expl_gradcam(model, x, sign):
    """Standard Grad-CAM (eq. 3.12) on the attention maps, with a backward pass. Used to verify that
    Grad-CAM Lite is identical and to measure what the backward pass costs."""
    torch, _, F = _torch()
    with torch.enable_grad():
        z, p, A, Fm = model(x, return_all=True)
        A.retain_grad()
        s = torch.as_tensor(sign, dtype=torch.float32, device=x.device).reshape(-1).expand(len(x))
        (z * s).sum().backward()
        alpha = A.grad.mean((2, 3))
        cam = F.relu((alpha[:, :, None, None] * A).sum(1)).detach()
    model.zero_grad(set_to_none=True)
    return _norm01(_up(cam))


def expl_scorecam(model, x, x_blur, sign, batch: int = 64):
    """Score-CAM (Wang et al., 2020) over the M attention maps (eqs. 3.14-3.15): each upsampled, min-max
    normalised map masks the face (the rest taken from the blurred copy); its weight is the softmax of the
    increase in target probability over the blurred baseline. M extra forward passes per image."""
    torch, _, F = _torch()
    with torch.no_grad():
        z, p, A, Fm = model(x, return_all=True)
        B, M = A.shape[:2]
        s = torch.as_tensor(sign, dtype=torch.float32, device=x.device).reshape(-1).expand(B)
        base = _forward_prob(model, x_blur, s)
        masks = _norm01(_up(A.reshape(B * M, *A.shape[2:])).reshape(B * M, -1)).reshape(B, M, 1, 224, 224)
        scores = torch.zeros(B, M, device=x.device)
        for b in range(B):
            xin = x[b:b + 1] * masks[b] + x_blur[b:b + 1] * (1 - masks[b])
            scores[b] = _forward_prob(model, xin, s[b:b + 1].expand(M), batch) - base[b]
        alpha = torch.softmax(scores, dim=1)
        cam = F.relu((alpha[:, :, None, None] * A.float()).sum(1))
    return _norm01(_up(cam))


def rise_masks(R: int = 1000, s: int = 7, p1: float = 0.5, size: int = 224, seed: int = SEED, device="cpu"):
    """RISE masks (Petsiuk et al., 2018): s x s Bernoulli(p1) grids, bilinearly upsampled and randomly shifted."""
    torch, _, F = _torch()
    g = torch.Generator().manual_seed(seed)
    cell = int(math.ceil(size / s))
    grid = (torch.rand(R, 1, s, s, generator=g) < p1).float()
    up = F.interpolate(grid, size=((s + 1) * cell, (s + 1) * cell), mode="bilinear", align_corners=False)
    dx = torch.randint(0, cell, (R,), generator=g)
    dy = torch.randint(0, cell, (R,), generator=g)
    m = torch.stack([up[i, :, dy[i]:dy[i] + size, dx[i]:dx[i] + size] for i in range(R)])
    return m.to(device)


def expl_rise(model, x, x_blur, sign, masks, p1: float = 0.5, batch: int = 250):
    """Input-perturbation saliency (eq. 3.16): sum_r f_c(x . m_r) m_r / (R p). R forward passes per image."""
    torch, _, _ = _torch()
    B, R = len(x), len(masks)
    s = torch.as_tensor(sign, dtype=torch.float32, device=x.device).reshape(-1).expand(B)
    out = torch.zeros(B, 224, 224, device=x.device)
    with torch.no_grad():
        for b in range(B):
            for i in range(0, R, batch):
                m = masks[i:i + batch]
                xin = x[b:b + 1] * m + x_blur[b:b + 1] * (1 - m)
                pr = _forward_prob(model, xin, s[b:b + 1].expand(len(m)), batch)
                out[b] += (pr[:, None, None] * m[:, 0]).sum(0)
    return _norm01(out / (R * p1))


def expl_feature_attribution(model, x):
    """Feature-level attribution (eq. 3.17): beta_n = sum_k |w_{k,n}| F_bar_n - one score per channel."""
    torch, _, _ = _torch()
    with torch.no_grad():
        z, p, A, Fm = model(x, return_all=True)
        w, _ = model.effective_head()
        return w.abs().sum(0)[None, :] * Fm.float().mean((2, 3))


def expl_feature_map(model, x):
    """Spatial projection of the feature-level attribution, sum_n beta_n F_n(i, j) (rectified), so that the
    channel account can be scored with the same pixel deletion/insertion and IoU as the spatial methods."""
    torch, _, F = _torch()
    with torch.no_grad():
        z, p, A, Fm = model(x, return_all=True)
        w, _ = model.effective_head()
        beta = w.abs().sum(0)[None, :] * Fm.float().mean((2, 3))
        m = F.relu((beta[:, :, None, None] * Fm.float()).sum(1))
    return _norm01(_up(m))


class OrtDetector:
    """Callable wrapper so an ONNX / INT8 model can be scored by the same perturbation code:
    OrtDetector(path)(x_tensor) -> logits tensor. Also returns (z, Fbar, A) via .outputs()."""

    def __init__(self, path: str, threads: int = 4, head_path: str | None = None):
        # head_path: the FP32 folded head (*_head.npz written by export_onnx) of the model this file was
        # quantised from; Grad-CAM Lite on an INT8 model combines its F_bar and A outputs with those weights.
        self.sess = ort_session(path, threads)
        head_path = head_path or path.replace(".onnx", "_head.npz")
        self.head = np.load(head_path) if os.path.exists(head_path) else None

    def outputs(self, x):
        xn = x.detach().cpu().numpy().astype(np.float32)
        return self.sess.run(None, {"x": xn})

    def __call__(self, x):
        torch, _, _ = _torch()
        return torch.from_numpy(self.outputs(x)[0].reshape(-1)).to(x.device)


def _auc_curve(y):
    """Area under a curve sampled at equally spaced fractions 0..1 (trapezoid)."""
    y = np.asarray(y, float)
    return float(((y[..., 1:] + y[..., :-1]) / 2).mean(-1)) if y.ndim == 1 else ((y[..., 1:] + y[..., :-1]) / 2).mean(-1)


def deletion_insertion(model, x, x_blur, maps, sign, steps: int = 20, batch: int = 256, seed: int = SEED):
    """Faithfulness (Sec. 3.6.3; Petsiuk et al., 2018). Pixels are ranked by the map and, in `steps` equal
    increments, deleted (replaced by the blurred copy) or inserted (into the blurred copy); the target
    probability is recorded at each step. Returns per-image deletion AUC (lower = more faithful),
    insertion AUC (higher = more faithful) and the two curves."""
    torch, _, _ = _torch()
    B = len(x)
    n = 224 * 224
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.rand(B, n, generator=g).to(x.device) * 1e-6  # random tie-breaking
    rank = torch.empty(B, n, dtype=torch.long, device=x.device)
    order = torch.argsort(maps.reshape(B, n).float() + noise, dim=1, descending=True)
    rank.scatter_(1, order, torch.arange(n, device=x.device).expand(B, n))
    ks = torch.linspace(0, n, steps + 1, device=x.device)
    s = torch.as_tensor(sign, dtype=torch.float32, device=x.device).reshape(-1).expand(B)
    dele, ins = np.zeros((B, steps + 1)), np.zeros((B, steps + 1))
    for b in range(B):
        m = (rank[b][None, :] < ks[:, None]).float().reshape(steps + 1, 1, 224, 224)
        xd = x[b:b + 1] * (1 - m) + x_blur[b:b + 1] * m
        xi = x_blur[b:b + 1] * (1 - m) + x[b:b + 1] * m
        pr = _forward_prob(model, torch.cat([xd, xi]), s[b:b + 1].expand(2 * (steps + 1)), batch).cpu().numpy()
        dele[b], ins[b] = pr[:steps + 1], pr[steps + 1:]
    return _auc_curve(dele), _auc_curve(ins), dele, ins


def channel_deletion(model, x, beta, sign, steps: int = 20, seed: int = SEED):
    """Faithfulness of a channel ranking (feature-level attribution): feature maps are zeroed in order of
    beta (top first) in `steps` increments and the target probability recomputed through the attention,
    pooling and head. Also returns the same curve for a random channel order, as the reference.
    Returns (AUC ranked, AUC random) per image - a faithful ranking gives the lower AUC."""
    torch, _, _ = _torch()
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        z, p, A, Fm = model(x, return_all=True)
        B, N = Fm.shape[:2]
        s = torch.as_tensor(sign, dtype=torch.float32, device=x.device).reshape(-1).expand(B)
        ks = np.linspace(0, N, steps + 1).round().astype(int)
        out = {}
        for kind in ("ranked", "random"):
            curve = np.zeros((B, steps + 1))
            for b in range(B):
                order = (torch.argsort(beta[b], descending=True).cpu().numpy() if kind == "ranked"
                         else rng.permutation(N))
                Fs = Fm[b:b + 1].float().repeat(steps + 1, 1, 1, 1)
                for j, k in enumerate(ks):
                    Fs[j, order[:k]] = 0
                Aa = model.attn(Fs)
                zz = model.head(model.head_bn(model.pool(Fs, Aa.float()))).squeeze(1)
                curve[b] = torch.sigmoid(zz * s[b]).cpu().numpy()
            out[kind] = _auc_curve(curve)
    return out["ranked"], out["random"]


def localisation(maps, masks, thr: float = 0.5):
    """IoU (eq. 3.25) of the thresholded normalised map with the ground-truth manipulation mask, and the
    share of the map's energy that falls inside the mask (energy-based pointing game)."""
    m = maps.detach().cpu().numpy() if hasattr(maps, "detach") else np.asarray(maps)
    g = np.asarray(masks, bool)
    b = m >= thr
    inter = (b & g).sum((1, 2))
    union = (b | g).sum((1, 2))
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    energy = (m * g).sum((1, 2)) / np.maximum(m.sum((1, 2)), 1e-12)
    return iou, energy


def pearson_maps(a, b):
    """Per-image Pearson correlation between two sets of maps (NaN where a map is constant)."""
    a = np.asarray(a, float).reshape(len(a), -1)
    b = np.asarray(b, float).reshape(len(b), -1)
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return np.where(den > 0, (a * b).sum(1) / np.maximum(den, 1e-12), np.nan)


def ffpp_masks(rows: pd.DataFrame, split: pd.DataFrame, mask_root: str | None = None, diff_thr: int = 20,
               size: int = 224) -> np.ndarray:  # noqa: C901
    """Ground-truth manipulation masks for FF++ fake face crops, cropped with the same square as the face.
    Official masks (FF++ download script, `-t masks`) are used when `mask_root` holds them; otherwise a
    difference mask is built from the fake frame and the aligned frame of its original video:
    |fake - original| (max over colour channels), Gaussian blur, threshold `diff_thr`, open + close."""
    import cv2
    path_of = dict(zip(split.vid, split.path))
    out = np.zeros((len(rows), size, size), bool)
    kern = np.ones((5, 5), np.uint8)
    official = {}
    if mask_root:  # index the official mask videos once: (method, "000_003") -> path
        for p in glob.glob(os.path.join(mask_root, "**", "masks", "**", "*.mp4"), recursive=True):
            meth = next((m for m in FFPP_METHODS if f"{os.sep}{m}{os.sep}" in p), None)
            if meth:
                official[(meth, _stem(p))] = p
    for i, r in enumerate(rows.itertuples()):
        method, pair = r.vid.split("_", 2)[1], r.vid.split("_", 2)[2]
        frame = int(r.frame)
        m = None
        if (method, pair) in official:
            fr, _ = read_frames(official[(method, pair)], [frame])
            if fr:
                m = fr[0].max(2) > 127
        if m is None:
            fk, _ = read_frames(path_of[r.vid], [frame])
            og, _ = read_frames(path_of["ffpp_original_" + pair.split("_")[0]], [frame])
            if not fk or not og or fk[0].shape != og[0].shape:
                out[i] = False
                continue
            d = np.abs(fk[0].astype(np.int16) - og[0].astype(np.int16)).max(2).astype(np.uint8)
            d = cv2.GaussianBlur(d, (5, 5), 0)
            m = cv2.morphologyEx(cv2.morphologyEx((d > diff_thr).astype(np.uint8), cv2.MORPH_OPEN, kern),
                                 cv2.MORPH_CLOSE, kern) > 0
        x0, y0, s = int(r.x0), int(r.y0), int(r.side)
        H, W = m.shape
        pad = max(0, -x0, -y0, x0 + s - W, y0 + s - H)
        mp = np.pad(m, pad) if pad else m
        crop = mp[y0 + pad:y0 + pad + s, x0 + pad:x0 + pad + s].astype(np.uint8)
        out[i] = cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST) > 0
    return out


def load_batch(rows: pd.DataFrame, packs: dict, stats: dict, device: str = "cpu"):
    """Normalised tensor batch [B, 3, 224, 224] plus the RGB images, for a set of face rows."""
    torch, _, _ = _torch()
    tf = build_transforms(False, stats["mean"], stats["std"])
    rd = PackReader(packs)
    imgs = [rd.read(r.pack, r.member) for r in rows.itertuples()]
    x = torch.stack([tf(image=im)["image"] for im in imgs]).to(device)
    return x, imgs


def time_call(fn, reps: int = 5, warmup: int = 1) -> float:
    """Mean wall-clock milliseconds per call."""
    for _ in range(warmup):
        fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps * 1000


# ======================================================================================
# 12. Final evaluation helpers (Sec. 3.6.1, 3.6.4)
# ======================================================================================
def bootstrap_metrics(v: pd.DataFrame, thr: float, n_boot: int = 1000, seed: int = SEED) -> dict:
    """95% percentile bootstrap intervals (resampling videos) for AUC, macro-F1 and balanced accuracy."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y, p = v.label.values.astype(int), v.prob.values
    pt = binary_metrics(y, p, thr)
    stats_ = {"auc": [], "f1_macro": [], "balanced_acc": []}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2:
            continue
        r = binary_metrics(y[i], p[i], thr)
        r["auc"] = roc_auc_score(y[i], p[i])
        for k in stats_:
            stats_[k].append(r[k])
    out = {}
    for k, vals in stats_.items():
        out[k] = pt[k]
        out[k + "_lo"], out[k + "_hi"] = np.percentile(vals, [2.5, 97.5])
    out["n"] = n
    return out


def paired_bootstrap(va: pd.DataFrame, vb: pd.DataFrame, thr_a: float, thr_b: float, n_boot: int = 1000,
                     seed: int = SEED) -> dict:
    """Difference A - B in AUC and macro-F1 on the same videos, with a 95% interval and a two-sided
    bootstrap p-value (share of resamples on the other side of zero, doubled)."""
    from sklearn.metrics import roc_auc_score
    m = va[["vid", "label", "prob"]].merge(vb[["vid", "prob"]], on="vid", suffixes=("_a", "_b"))
    y, pa, pb = m.label.values.astype(int), m.prob_a.values, m.prob_b.values
    rng = np.random.default_rng(seed)
    d_auc, d_f1 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        d_auc.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
        d_f1.append(binary_metrics(y[i], pa[i], thr_a)["f1_macro"] - binary_metrics(y[i], pb[i], thr_b)["f1_macro"])
    res = {"n": len(y)}
    for k, d, point in (("auc", d_auc, roc_auc_score(y, pa) - roc_auc_score(y, pb)),
                        ("f1_macro", d_f1, binary_metrics(y, pa, thr_a)["f1_macro"] - binary_metrics(y, pb, thr_b)["f1_macro"])):
        d = np.array(d)
        res[f"d_{k}"] = point
        res[f"d_{k}_lo"], res[f"d_{k}_hi"] = np.percentile(d, [2.5, 97.5])
        res[f"p_{k}"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return res


def composite_scores(df: pd.DataFrame, cols: dict, weights: dict) -> pd.Series:
    """Eq. (3.26). cols maps role -> column, roles: 'f1' (higher better), 'latency' and 'cost' (lower
    better), optional 'faith' (higher better). Each column is min-max normalised over the candidates;
    weights (same roles) are rescaled to sum to one over the roles present."""
    w = {k: v for k, v in weights.items() if k in cols}
    tot = sum(w.values())
    score = pd.Series(0.0, index=df.index)
    for role, col in cols.items():
        x = df[col].astype(float)
        nx = (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x * 0 + 0.5
        score += w[role] / tot * (1 - nx if role in ("latency", "cost") else nx)
    return score


WEIGHTINGS = {
    "equal": dict(f1=0.25, latency=0.25, cost=0.25, faith=0.25),
    "accuracy_weighted": dict(f1=0.55, latency=0.15, cost=0.15, faith=0.15),
    "efficiency_weighted": dict(f1=0.15, latency=0.35, cost=0.35, faith=0.15),
}


# ======================================================================================
# 10. Command line (NB2/NB4 launch one process per GPU; NB5 benchmarks one model per process)
# ======================================================================================
def _cli_train(args):
    faces, packs = load_faces_index(args.data_roots)
    split = load_split(args.data_roots)
    stats = json.load(open(find_one("stats.json", args.data_roots)))
    cfg = json.loads(args.cfg) if args.cfg else {}
    device = f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu"
    for name in args.backbones.split(","):
        out = os.path.join(args.out, name)
        done_flag = os.path.join(out, "screening.json")
        if os.path.exists(done_flag) and json.load(open(done_flag)).get("finished"):
            log(f"[{name}] already finished - skipping (delete {done_flag} to retrain)")
            continue
        summ = train_detector(name, faces, packs, split, stats, out, device, cfg)
        save_json(summ, os.path.join(out, "summary.json"))
        if os.path.exists(os.path.join(out, "best.pt")):
            model, _ = load_detector(os.path.join(out, "best.pt"), device)
            preds = predict_splits(model, faces, packs, split, stats, device,
                                   num_workers=cfg.get("num_workers", 4))
            preds.to_csv(os.path.join(out, "preds.csv"), index=False)
            row = screening_row(name, model.cpu(), preds, os.path.join(out, "best.pt"))
            save_json({**row, **summ}, os.path.join(out, "screening.json"))
            log(f"[{name}] done: {row}")


def _cli_jobs(args):
    """Run a list of training jobs (JSON) on one device. Each job:
    {"name", "backbone", "out", "init": ckpt or null, "prune_ratio": float or null,
     "prune_steps": int (default 1 = one-shot), "step_cfg": {...} (training between pruning steps),
     "teacher": teacher_frames.csv or null, "cfg": {...}, "predict": true/false}
    Iterative pruning: k steps, each removing 1-(1-rho)^(1/k) of every layer's filters, with a short
    distillation fine-tune after each step and the full fine-tune (cfg) after the last."""
    faces, packs = load_faces_index(args.data_roots)
    split = load_split(args.data_roots)
    stats = json.load(open(find_one("stats.json", args.data_roots)))
    device = f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu"
    jobs = json.load(open(args.jobs))
    teachers = {}
    for job in jobs:
        out, name = job["out"], job["name"]
        flag = os.path.join(out, "result.json")
        if os.path.exists(flag) and json.load(open(flag)).get("finished"):
            log(f"[{name}] already finished - skipping")
            continue
        cfg = job.get("cfg", {})
        model = None
        if job.get("init"):
            model, ck = load_detector(job["init"], "cpu")
            model.train()
        tz = None
        if job.get("teacher"):
            if job["teacher"] not in teachers:
                t = pd.read_csv(job["teacher"])
                teachers[job["teacher"]] = t.set_index(["vid", "frame"])["logit"]
            tz = teachers[job["teacher"]]
        rho, k = job.get("prune_ratio"), int(job.get("prune_steps") or 1)
        if rho and not os.path.exists(os.path.join(out, "last.pt")):  # (on resume, last.pt holds the pruned model)
            model = model if model is not None else build_model(job["backbone"], cfg.get("M", 32), False)
            r_step = 1 - (1 - rho) ** (1 / k)
            for i in range(k):
                step_dir = os.path.join(out, f"step{i}")
                if i < k - 1 and os.path.exists(os.path.join(step_dir, "step_done.json")):
                    model, _ = load_detector(os.path.join(step_dir, "best.pt"), "cpu")
                    model.train()
                    continue
                model = prune_detector(model, r_step)
                model.pruned_ratio = round(1 - (1 - r_step) ** (i + 1), 4)
                log(f"[{name}] pruning step {i + 1}/{k}: params {count_params(model) / 1e6:.3f}M")
                model.train()
                if i < k - 1:  # short distillation fine-tune between steps
                    train_detector(job["backbone"], faces, packs, split, stats, step_dir, device,
                                   {**cfg, **job.get("step_cfg", {})}, model=model, teacher_z=tz,
                                   meta={"prune_step": i + 1})
                    model, _ = load_detector(os.path.join(step_dir, "best.pt"), "cpu")
                    model.train()
                    save_json({"step": i + 1}, os.path.join(step_dir, "step_done.json"))
        meta = {key: job.get(key) for key in ("init", "prune_ratio", "prune_steps", "teacher")}
        meta.update(kd_T=cfg.get("kd_T"), kd_lambda=cfg.get("kd_lambda"))
        summ = train_detector(job["backbone"], faces, packs, split, stats, out, device, cfg, model=model,
                              teacher_z=tz, meta=meta)
        res = {**summ, "job": name, **meta}
        if job.get("predict", True) and os.path.exists(os.path.join(out, "best.pt")):
            m, _ = load_detector(os.path.join(out, "best.pt"), device)
            preds = predict_splits(m, faces, packs, split, stats, device, num_workers=cfg.get("num_workers", 4))
            preds.to_csv(os.path.join(out, "preds.csv"), index=False)
            ev = evaluate(preds, name)
            ev.to_csv(os.path.join(out, "eval.csv"), index=False)
            m = m.cpu()
            res.update(params_M=count_params(m) / 1e6, gflops=count_flops(m) / 1e9,
                       **{f"{r.split}_{k}": getattr(r, k) for r in ev.itertuples() for k in ("auc", "f1_macro")})
        save_json(res, flag)
        log(f"[{name}] done: {res}")


def find_one(name: str, roots: list[str]) -> str:
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not found under {roots}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="dfd_core command line")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train one or more backbones sequentially on one device")
    t.add_argument("--backbones", required=True, help="comma-separated, e.g. mobilenetv3_small,shufflenetv2")
    t.add_argument("--gpu", type=int, default=0, help="GPU index, -1 for CPU")
    t.add_argument("--out", required=True)
    t.add_argument("--data-roots", nargs="+", default=[INPUT_ROOT, WORK])
    t.add_argument("--cfg", default="", help="JSON overrides of DEFAULT_TRAIN_CFG")
    j = sub.add_parser("jobs", help="run a JSON list of training jobs (distillation / pruning) on one device")
    j.add_argument("--jobs", required=True)
    j.add_argument("--gpu", type=int, default=0)
    j.add_argument("--data-roots", nargs="+", default=[INPUT_ROOT, WORK])
    b = sub.add_parser("bench", help="CPU benchmark of one ONNX model (or several = an ensemble); prints JSON")
    b.add_argument("--onnx", nargs="+", required=True)
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--reps", type=int, default=100)
    b.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args(argv)
    if args.cmd == "train":
        _cli_train(args)
    elif args.cmd == "jobs":
        _cli_jobs(args)
    elif args.cmd == "bench":
        print("BENCH_JSON " + json.dumps(bench_onnx(args.onnx, args.threads, args.warmup, args.reps)))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dfd_core as _self  # classes must pickle as dfd_core.WSDANDetector, not __main__.WSDANDetector
    _self.main()

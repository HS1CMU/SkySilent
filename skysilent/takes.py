"""Recorded takes -> what the models read: 25 fps crops of the mouth, and of the whole face for FLARE."""
import json
import time

import av
import cv2
import numpy as np

from .paths import FACE_MODEL, TAKES
from .script import prompts
from lipflow.face import FaceTracker, mouth_rois
from lipflow.vsr import LipReader


def complete(session: str) -> bool:
    """Whether every sentence of the session has been recorded."""
    todo = prompts(session)
    return bool(todo) and all((TAKES / session / f"{p['key']}.json").exists() for p in todo)


def next_calibration() -> str | None:
    """Which session `skysilent calibrate` records: the first calibration, then the one for another place or light.
    None when both are there."""
    return next((s for s in ("calib", "calib2") if not complete(s)), None)


def face_crops(grays: list, boxes: list, scale: float = 1.6, size: int = 96) -> np.ndarray:
    """Square grey crops around the whole face, for the reader that also looks at the face (FLARE). The box is
    averaged over 9 frames so the crop does not shake. After Silent Dictation's roi.face_crops (Apache-2.0)."""
    found = [b for b in boxes if b is not None]
    if not found or not grays:
        return np.zeros((0, size, size), np.uint8)
    arr = np.array([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]))
                    for b in (b if b is not None else found[0] for b in boxes)], dtype=np.float64)
    pad = np.pad(arr, ((4, 4), (0, 0)), mode="edge")
    arr = np.stack([np.convolve(pad[:, i], np.ones(9) / 9, mode="valid") for i in range(3)], 1)
    out = np.empty((len(grays), size, size), np.uint8)
    for i, (g, (cx, cy, side)) in enumerate(zip(grays, arr)):
        k = size / (side * scale)
        m = np.array([[k, 0, size / 2 - cx * k], [0, k, size / 2 - cy * k]], dtype=np.float32)
        out[i] = cv2.warpAffine(g, m, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return out


def box(obs) -> tuple | None:
    """The face's bounding box from the tracker's landmarks."""
    return None if obs is None else (*obs.pts.min(0), *obs.pts.max(0))


def _crop(video) -> dict:
    tracker, ts, grays, anchors, opening, boxes = FaceTracker(FACE_MODEL), [], [], [], [], []
    with av.open(str(video)) as c:
        for f in c.decode(video=0):
            img = f.to_ndarray(format="bgr24")
            t = float(f.pts * f.time_base)
            obs = tracker.detect(img, int(t * 1000))
            ts.append(t)
            grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            anchors.append(obs.anchors if obs else None)
            opening.append(obs.mouth_open if obs else np.nan)
            boxes.append(box(obs))
    tracker.close()
    idx = LipReader.resample(ts, len(ts))
    t = time.perf_counter()
    rois = mouth_rois([grays[i] for i in idx], [anchors[i] for i in idx])
    crop_s = time.perf_counter() - t
    faces = face_crops([grays[i] for i in idx], [boxes[i] for i in idx])
    return {"crop_s": crop_s,
            "rois": rois if rois is not None else np.zeros((0, 96, 96), np.uint8), "faces": faces,
            "face_ratio": np.mean([a is not None for a in anchors]), "mouth_open": np.array(opening, np.float32),
            "ts": np.array(ts)}


def load(session: str, faces: bool = False) -> list[dict]:
    """[{key, id, text, session, rois, face_ratio, faces?}], cropped once and cached next to the video.
    The face crops live in their own file, so asking for them later leaves the mouth crops exactly as they were."""
    out = []
    for meta_path in sorted((TAKES / session).glob("*.json")):
        meta, video, cache = json.loads(meta_path.read_text()), meta_path.with_suffix(".mp4"), meta_path.with_suffix(".npz")
        face_cache = meta_path.with_suffix(".face.npz")
        if not cache.exists() or cache.stat().st_mtime < video.stat().st_mtime:
            made = _crop(video)
            np.savez_compressed(face_cache, faces=made.pop("faces"))
            np.savez_compressed(cache, **made)
        d = np.load(cache)
        take = {**meta, "rois": d["rois"], "face_ratio": float(d["face_ratio"]), "crop_s": float(d["crop_s"])}
        if faces:
            if not face_cache.exists() or face_cache.stat().st_mtime < video.stat().st_mtime:
                np.savez_compressed(face_cache, faces=_crop(video)["faces"])
            take["faces"] = np.load(face_cache)["faces"]
        out.append(take)
    return out

"""Record yourself mouthing the calibration sentences. Space starts and stops a take.

Everything stays in data/takes/<session>/ on this Mac: an .mp4 without sound and a .json. Only the camera is
opened, never the microphone. Nothing is uploaded.
"""
import json
import time
from datetime import datetime
from fractions import Fraction

import av
import cv2
import numpy as np

from .paths import FACE_MODEL, TAKES
from .script import SESSIONS, prompts
from lipflow.camera import list_cameras, open_capture, resolve_camera
from lipflow.face import FaceTracker

POST_ROLL = 0.4  # keep filming a little after Space: the model needs frames after the last word
FAST_ROLL = 0.2  # --fast: half of that. On recorded takes the readers read as well without the last frames
WINDOW = "SkySilent recorder"


def save_video(path, frames: list, ts: list[float]):
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as out:
        s = out.add_stream("libx264", rate=30, options={"crf": "16", "preset": "veryfast"})
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.codec_context.time_base = s.time_base = Fraction(1, 1000)
        last = -1
        for f, t in zip(frames, ts):
            vf = av.VideoFrame.from_ndarray(f, format="bgr24")
            last = max(last + 1, round((t - ts[0]) * 1000))  # real capture times, not a nominal 30 fps
            vf.pts, vf.time_base = last, s.codec_context.time_base
            out.mux(s.encode(vf))
        out.mux(s.encode())


def _draw(frame, lines, color, face_px, warn=""):
    """The window's picture for one camera frame, mirrored: in the bar's look (panel.py), or, should that fail on
    some Mac, in plain type. What is shown is the same either way."""
    view = cv2.flip(frame, 1)
    try:
        from . import panel
        return panel.compose(view, lines, color, face_px, warn)
    except Exception:  # drawing must never stop a recording
        return _plain(cv2.flip(frame, 1), lines, color, face_px, warn)


def _plain(view, lines, color, face_px, warn=""):
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, 0), (w, 150 + 48 * max(0, len(lines) - 3)), (20, 20, 20), -1)
    for i, (text, scale) in enumerate(lines):
        cv2.putText(view, text, (30, 45 + i * 48), cv2.FONT_HERSHEY_SIMPLEX, scale, color if i == 1 else (200, 200, 200),
                    2 if i == 1 else 1, cv2.LINE_AA)
    if warn:
        cv2.putText(view, warn, (30, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 160, 255), 2, cv2.LINE_AA)
    ok = face_px >= 200
    note = "no face" if not face_px else f"face {face_px}px" + ("" if ok else "  - come closer")
    cv2.putText(view, note, (30, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 220, 120) if ok else (60, 60, 255), 2)
    return view


def ask_permission():
    """Let macOS ask for the camera now and wait for the answer, instead of failing on the first take."""
    from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
    from Foundation import NSDate, NSRunLoop
    for kind, name in [(AVMediaTypeVideo, "Camera")]:
        if AVCaptureDevice.authorizationStatusForMediaType_(kind) == 0:  # not asked yet
            AVCaptureDevice.requestAccessForMediaType_completionHandler_(kind, lambda granted: None)
            while AVCaptureDevice.authorizationStatusForMediaType_(kind) == 0:
                NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.2))
        if AVCaptureDevice.authorizationStatusForMediaType_(kind) != 3:
            raise SystemExit(f"{name} is off for this terminal. Turn it on in System Settings > Privacy & Security > "
                             f"{name}, then quit Terminal completely and try again.")


def open_camera(camera: str = "auto", window: bool = True):
    idx = resolve_camera(camera)
    print("Camera:", next((c["name"] for c in list_cameras() if c["index"] == idx), idx))
    cap = open_capture(idx, 1280, 720)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Close other apps that use it and try again.")
    if window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)
    return cap


def _save(out, p: dict, rec: dict, session: str) -> str:
    """Write one take. Returns the reason it was not kept, or ""."""
    ts, meta = rec["ts"], {**p, "session": session, "pressed_start": rec["t"], "pressed_stop": rec["stop"], "t0": rec["ts"][0],
                           "frames": len(rec["frames"]), "recorded": datetime.now().isoformat(timespec="seconds")}
    if rec["stop"] - rec["t"] < 0.5:
        return "Too short, not saved. Press Space, say it, then press Space again."
    save_video(out / f"{p['key']}.mp4", rec["frames"], ts)
    (out / f"{p['key']}.json").write_text(json.dumps(meta, indent=1))
    return ""


def run(session: str, camera: str = "auto"):
    """Record one session (calib, calib2 or more) in the window. Started again, it continues where it stopped."""
    ask_permission()
    cap = open_camera(camera)
    tracker, t0 = FaceTracker(FACE_MODEL), time.time()
    _session(session, cap, tracker, t0)
    cap.release()
    cv2.destroyAllWindows()
    todo = prompts(session)
    print(f"{session}: {sum((TAKES / session / (p['key'] + '.json')).exists() for p in todo)}/{len(todo)} takes")


def calibrate(camera: str = "auto"):
    """The 40 calibration sentences where you sit now: the first time as `calib`, the second time (another place or
    light) as `calib2`. `--calib auto` then tunes the readers on the newer one."""
    from .takes import complete, next_calibration
    session = next_calibration()
    if session is None:
        raise SystemExit("Both calibrations are recorded (data/takes/calib and data/takes/calib2), and a third is not built. "
                         "To calibrate for a new place, move data/takes/calib2 somewhere else and delete the files in data/tuned "
                         "whose names begin with tuned_, flare_tuned_ or braven_tuned_: the readers are tuned again at the next "
                         "start. Then start this again.")
    print(f"Recording the calibration as '{session}': 40 short sentences, mouthed without sound, about four minutes. "
          "Sit where you will use it.")
    run(session, camera)
    if complete(session):
        print("\nCalibrated. Now double-click Bar.command. Its first start tunes the lip readers to your face: once, "
              "some minutes, then they are kept.")


def _session(session, cap, tracker, t0):
    """One session in the open window, until every sentence is recorded or Q is pressed."""
    mode, _ = SESSIONS[session]
    out, todo = TAKES / session, prompts(session)
    out.mkdir(parents=True, exist_ok=True)
    i, rec, stop_at, n, face_px, warn = 0, None, None, 0, 0, ""
    while i < len(todo) and (out / f"{todo[i]['key']}.json").exists():
        i += 1
    intro = i < len(todo)  # the way to say it, in large type, until Space: easy to miss as a small line
    while True:
        ok, frame = cap.read()
        now = time.time()
        if not ok:
            continue
        n += 1
        if n % 5 == 0 and rec is None:  # the position hint only; takes are tracked properly afterwards
            obs = tracker.detect(frame, int((now - t0) * 1000))
            face_px = int(np.ptp(obs.pts[:, 0])) if obs else 0
        if rec is not None:
            rec["frames"].append(frame)
            rec["ts"].append(now)
            if stop_at and now >= stop_at:
                warn = _save(out, todo[i], rec, session)
                i += not warn
                rec = stop_at = None
        done = i >= len(todo)
        text = "All done. Press Q." if done else todo[i]["text"]
        head = f"{min(i + 1, len(todo))}/{len(todo)}   {mode}"
        if intro:
            text = mode
        hint = "How to say this part. Space = got it" if intro else "REC   Space = stop" if rec else "Space = start    B = redo previous    Q = quit (progress is kept)"
        rows = [(head, 0.8), (text, 1.3), (hint, 0.7)]
        cv2.imshow(WINDOW, _draw(frame, rows, (80, 80, 255) if rec else (90, 220, 255) if intro else (255, 255, 255),
                                 face_px, warn))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and intro:
            intro = False
        elif key == ord(" ") and not done and stop_at is None:
            if rec is None:
                warn = ""
                rec = {"t": time.time(), "stop": 0.0, "frames": [], "ts": []}
            else:
                rec["stop"], stop_at = now, now + POST_ROLL
        elif key in (ord("b"), ord("B")) and rec is None and i > 0:
            i, warn = i - 1, ""
            for ext in ("json", "mp4", "npz"):
                (out / f"{todo[i]['key']}.{ext}").unlink(missing_ok=True)
        elif key in (ord("q"), ord("Q")):
            return

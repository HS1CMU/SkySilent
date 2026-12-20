"""A nod or a shake of the head while the key is held: yes and no for Skydive, without a word and without a lip reader.

Short answers are where lip reading is weakest, and a "yes" has to arrive while Skydive still waits for it. A nod is
seen on this Mac in the frames the bar films anyway, so it costs no reading and no GPT.

What is watched is the tip of the nose against the line between the outer corners of the eyes. Turning the head
moves it along that line (yaw), nodding moves it across (pitch). Both are divided by the distance between the eyes,
so how far you sit does not matter, and neither a tilted head nor a face that moves as a whole changes them.

`skysilent nod` is a window to try it in: it shows what was seen and by how much, and sends nothing.
"""
from __future__ import annotations

import time

import numpy as np

# In eye distances. Measured with these functions on 160 recorded mouthed sentences: the nose tip
# travelled across the eye line (as in a nod) 0.037 at the median and 0.075 at the most, along it (as in a shake) 0.017
# and 0.039, and the lips opened by 0.20 at the median and never by less than 0.115. In the 223 pieces of those takes,
# 0.8 s long, in which the lips were still, the head moved 0.053 at the most across and 0.027 along. On the author's
# face as the tracker sees it the nose tip stands 0.43 eye distances in front of the eye corners, which makes a nod of
# ten degrees down and back about 0.07 and ten degrees to each side about 0.15. With the numbers below none of the 160
# takes, and none of 3405 pieces of them (0.8 s and 1.5 s long), is taken for a nod or a shake. There are no recordings
# of real nods yet: `skysilent nod` keeps the numbers of yours in data/live/nod.log, to set these by.
SWING = 0.065  # the nose tip has to travel this far, and come back
CLEAR = 1.5    # and this many times farther than in the other direction
STILL = 0.06   # the lips may open this much at most (FaceObs.mouth_open): about half the least of any mouthed sentence
LONGEST = 4.0  # seconds: a longer take is no nod, whatever the head did
SAID = {"nod": "yes, go ahead", "shake": "no, stop, do not do that"}  # what Skydive gets


def pose(pts: np.ndarray) -> tuple[float, float]:
    """(yaw, pitch) from the tracker's landmarks: where the nose tip is against the eyes, in eye distances."""
    e = pts[263] - pts[33]
    d = float(np.hypot(*e)) + 1e-6
    u = e / d
    n = pts[1] - (pts[33] + pts[263]) / 2
    return float(n @ u) / d, float(u[0] * n[1] - u[1] * n[0]) / d


def turns(trace, swing: float) -> int:
    """How often the trace turns back after it has travelled `swing` or more: down and up again is one turn."""
    count, way, far = 0, 0, trace[0]
    for x in trace[1:]:
        if way == 0:
            if abs(x - far) >= swing:
                way, far = (1 if x > far else -1), x
        elif (x - far) * way > 0:
            far = x          # still going the same way
        elif abs(x - far) >= swing:
            count, way, far = count + 1, -way, x
    return count


def measure(poses: list, mouth: list) -> dict | None:
    """How far the head and the lips moved in one take. poses: (yaw, pitch) or None for each frame.
    None when the face was seen in too few frames to tell."""
    seen = [p for p in poses if p is not None]
    if len(seen) < 6:
        return None
    smooth = lambda v: np.median(np.stack([np.r_[v[0], v[:-1]], v, np.r_[v[1:], v[-1]]]), 0)  # one wild frame does not count
    yaw, pitch = (smooth(np.array([p[i] for p in seen])) for i in (0, 1))
    lips = np.array([m for m in mouth if m is not None and m == m])
    return {"yaw": float(np.ptp(yaw)), "pitch": float(np.ptp(pitch)), "lips": float(np.ptp(smooth(lips))) if len(lips) else 0.0,
            "yaw_turns": turns(yaw, SWING / 2), "pitch_turns": turns(pitch, SWING / 2)}


def gesture(poses: list, mouth: list, seconds: float = 0.0) -> str | None:
    """What the head said in the frames of one take: "nod", "shake", "still" or None.

    None: the lips moved as in speech (or there was no face), so it is a sentence for the lip readers.
    "still": the lips did not move and the head made neither clearly: there is nothing to read and nothing to send.
    A head that went one way and stayed there is no nod, and neither is anything in a take longer than LONGEST."""
    m = measure(poses, mouth)
    if m is None or m["lips"] > STILL:
        return None
    if seconds <= LONGEST:
        if m["pitch"] >= SWING and m["pitch"] >= CLEAR * m["yaw"] and m["pitch_turns"] >= 1:
            return "nod"
        if m["yaw"] >= SWING and m["yaw"] >= CLEAR * m["pitch"] and m["yaw_turns"] >= 1:
            return "shake"
    return "still"


def run(camera: str = "auto"):
    """The window to try it in: Space starts and stops a take, as holding the key does on the bar. Shows what was
    seen and the numbers behind it, and keeps the numbers (never a picture) in data/live/nod.log."""
    import json

    import cv2

    from .paths import DATA, FACE_MODEL
    from .record import WINDOW, _draw, ask_permission, open_camera
    from lipflow.face import FaceTracker

    ask_permission()
    cap, tracker, t0 = open_camera(camera), FaceTracker(FACE_MODEL), time.time()
    rec, lines, face_px = None, [], 0
    while True:
        ok, frame = cap.read()
        now = time.time()
        if not ok:
            continue
        obs = tracker.detect(frame, int((now - t0) * 1000))
        face_px = int(np.ptp(obs.pts[:, 0])) if obs else 0
        if rec is not None:
            rec["poses"].append(pose(obs.pts) if obs else None)
            rec["mouth"].append(obs.mouth_open if obs else None)
        hint = "REC   Space = stop" if rec else "Space = start, then nod or shake your head, Space again    Q = quit"
        view = _draw(frame, [("NOD OR SHAKE   nothing is sent", 0.8), ("Watching your head" if rec else "Ready", 1.3), (hint, 0.7)],
                     (80, 80, 255) if rec else (255, 255, 255), face_px, "")
        if lines and not rec:
            cv2.rectangle(view, (0, 150), (view.shape[1], 285), (20, 20, 20), -1)
            cv2.putText(view, lines[0], (30, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 230, 120), 2, cv2.LINE_AA)
            for i, text in enumerate(lines[1:]):
                cv2.putText(view, text, (30, 235 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if rec is None:
                rec, lines = {"t": now, "poses": [], "mouth": []}, []
            else:
                seconds = now - rec["t"]
                m, g = measure(rec["poses"], rec["mouth"]), gesture(rec["poses"], rec["mouth"], seconds)
                if m is None:
                    lines = ["No face in that one", "Sit so that the camera sees your face, and try again."]
                else:
                    lines = [{"nod": "NOD  ->  " + SAID["nod"], "shake": "SHAKE  ->  " + SAID["shake"],
                              "still": "Neither, and the lips were still: nothing would be sent"}.get(g, "The lips moved: this would be read as a sentence"),
                             f"up and down {m['pitch']:.2f} (a nod needs {SWING}), turned back {m['pitch_turns']}x     "
                             f"left and right {m['yaw']:.2f} (a shake needs {SWING}), turned back {m['yaw_turns']}x",
                             f"lips {m['lips']:.2f} (at most {STILL})     {seconds:.1f} s (at most {LONGEST:.0f})"]
                print("\n".join(lines) + "\n", flush=True)
                (DATA / "live").mkdir(parents=True, exist_ok=True)
                with open(DATA / "live" / "nod.log", "a") as f:
                    f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "seen": g, "seconds": round(seconds, 2),
                                        **{k: round(v, 3) for k, v in (m or {}).items()}}) + "\n")
                rec = None
        elif key in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()

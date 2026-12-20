"""How the calibration window looks: the bar's own capsule, type and mark, laid over the camera picture.

record._draw() hands over the same things it always drew (the lines of text, the state's colour, how wide the face
is, a warning) and gets the picture back. Nothing here decides anything: it only draws. The capsule is nearly black
with a hairline rim, as the bar is; the sentence stands in the system's type; keys are shown as key caps; and the
mark, a hexagonal window on a sky, turns a sixth with every beat while a take is being filmed.

Drawing type is slow next to a camera frame, so every piece is drawn once and kept: the capsule for a given text,
the mark for each step of its turn. Laying the kept pieces over a frame costs a millisecond or two.
"""
from __future__ import annotations

import functools
import re
import time

import cv2
import numpy as np
import Quartz
from AppKit import (NSBezierPath, NSBitmapImageRep, NSCalibratedRGBColorSpace, NSColorSpace, NSFont, NSGradient, NSGraphicsContext,
                    NSMakeRect, NSMakeSize)

from . import bar

REC, INTRO = (80, 80, 255), (90, 220, 255)   # the colours record.py names its states by (blue, green, red)
EDGE, TOP, HIGH, ROUND = 24, 16, 120, 30     # the capsule: its margin, how high it is, how round
MARK = 72                                    # how wide the mark is in it
STEPS = 48                                   # pictures of the mark for one beat
FILMING = "REC   Space = stop"                # what record.py writes under the sentence during a take (see _ahead)
RED, AMBER, GREEN = (0xFF, 0x5A, 0x52), (0xFF, 0xB0, 0x40), (0x6C, 0xDC, 0x8C)


def _picture(w: int, h: int, draw) -> np.ndarray:
    """draw() into an empty picture w by h (top-left origin) -> a piece ready to lay over a frame:
    (its colour already times its opacity, how much of what is under it shows through, 0 to 256)."""
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, w, h, 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0)
    rep.setSize_(NSMakeSize(w, h))
    cg = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep).CGContext()
    Quartz.CGContextTranslateCTM(cg, 0, h)
    Quartz.CGContextScaleCTM(cg, 1, -1)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithCGContext_flipped_(cg, True))
    try:
        draw()
    finally:
        NSGraphicsContext.restoreGraphicsState()
    png = rep.representationUsingType_properties_(4, None)
    got = cv2.imdecode(np.frombuffer(bytes(png), np.uint8), cv2.IMREAD_UNCHANGED)
    alpha = got[:, :, 3:4].astype(np.uint16)
    ink = ((got[:, :, :3].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    return ink, ((255 - alpha) * 256 + 127) // 255


def _font(size: float, weight: float = 0.0):
    return NSFont.systemFontOfSize_weight_(size, weight)


def _pieces(hint: str) -> list[tuple]:
    """A line of hints as the window gives it ("Space = start    B = redo previous") -> key caps and words."""
    out = []
    for part in (p.strip() for p in re.split(r"\s{3,}", hint) if p.strip()):
        key, eq, what = part.partition(" = ")
        if eq and len(key) <= 6 and " " not in key:
            out += [("key", key), ("text", what)]
        else:
            out.append(("rec" if part == "REC" else "text", part))
    return out


@functools.lru_cache(maxsize=64)
def _capsule(lines: tuple, state: str, w: int) -> tuple:
    """The capsule with everything written in it but the mark. -> (picture, how high it is)."""
    extra = max(0, len(lines) - 3)
    high, wide = HIGH + 26 * extra, w - 2 * EDGE
    pad = 30  # room round it for the shadow and the glow

    def draw():
        shell = bar._round(pad, pad, wide, high, ROUND)
        # what falls outside: a shadow, and while filming a glow in the accent colour
        NSGraphicsContext.saveGraphicsState()
        outside = NSBezierPath.bezierPathWithRect_(NSMakeRect(0, 0, wide + 2 * pad, high + 2 * pad))
        outside.appendBezierPath_(shell)
        outside.setWindingRule_(1)
        outside.addClip()
        bar._rgb(0, 0, 0).setFill()
        for alpha, blur, drop in ((0.42, 22, 8), (0.28, 5, 2)):
            bar._shadow(bar._rgb(0, 0, 0, alpha), blur, -drop)
            shell.fill()
        if state == "rec":
            bar._shadow(bar._rgb(*bar.ACCENT, 0.55), 18, 0)
            shell.fill()
        NSGraphicsContext.restoreGraphicsState()
        # the body: the bar's colour, the camera a little visible through it, a soft light across its top
        NSGraphicsContext.saveGraphicsState()
        shell.addClip()
        bar._rgb(*bar.BODY, 0.90).setFill()
        NSBezierPath.fillRect_(NSMakeRect(pad, pad, wide, high))
        NSGradient.alloc().initWithStartingColor_endingColor_(bar._white(0.05), bar._white(0)).drawFromPoint_toPoint_options_((0, pad), (0, pad + 30), 0)
        NSGraphicsContext.restoreGraphicsState()
        # the rim, a hairline lit from above; in the accent colour while filming
        base = bar.ACCENT if state == "rec" else (255, 255, 255)
        strong = 0.75 if state == "rec" else 0.26
        NSGraphicsContext.saveGraphicsState()
        ring = bar._round(pad, pad, wide, high, ROUND)
        ring.appendBezierPath_(bar._round(pad + 1, pad + 1, wide - 2, high - 2, ROUND - 1))
        ring.setWindingRule_(1)
        ring.addClip()
        NSGradient.alloc().initWithColors_atLocations_colorSpace_(
            [bar._rgb(*base, strong), bar._rgb(*base, strong * 0.3), bar._rgb(*base, strong * 0.55)], (0.0, 0.55, 1.0),
            NSColorSpace.sRGBColorSpace()).drawFromPoint_toPoint_options_((0, pad), (0, pad + high), 0)
        NSGraphicsContext.restoreGraphicsState()
        # the words
        x, room = pad + 112, wide - 112 - 28
        head = lines[0] if lines else ""
        bar._text(head, _font(13, 0.23), bar._white(0.55)).drawAtPoint_((x, pad + 17))
        main = lines[1] if len(lines) > 1 else ""
        size = 30.0
        ink = bar._rgb(*bar.ACCENT) if state == "intro" else bar._white(1)
        word = bar._text(main, _font(size, 0.3), ink)
        while word.size().width > room and size > 14:   # a long sentence is set smaller, never cut
            size -= 1
            word = bar._text(main, _font(size, 0.3), ink)
        word.drawAtPoint_((x, pad + 36 + (30 - size) * 0.6))
        y = pad + 84
        for line in lines[2:]:
            at = x
            for kind, text in _pieces(line):
                if kind == "key":
                    label = bar._text(text, _font(12, 0.3), bar._white(0.92))
                    width = label.size().width
                    cap = bar._round(at + 0.5, y - 1.5, width + 13, 20, 6)
                    bar._white(0.10).setFill()
                    cap.fill()
                    bar._white(0.34).setStroke()
                    cap.setLineWidth_(1)
                    cap.stroke()
                    label.drawAtPoint_((at + 7, y + 8.5 - label.size().height / 2))
                    at += width + 13 + 7
                elif kind == "rec":
                    bar._rgb(*RED).setFill()
                    NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(at, y + 3.5, 10, 10)).fill()
                    label = bar._text("REC", _font(12.5, 0.4), bar._rgb(*RED))
                    label.drawAtPoint_((at + 16, y + 8.5 - label.size().height / 2))
                    at += 16 + label.size().width + 18
                else:
                    label = bar._text(text, _font(13), bar._white(0.62))
                    label.drawAtPoint_((at, y + 8.5 - label.size().height / 2))
                    at += label.size().width + 18
            y += 26

    return _picture(wide + 2 * pad, high + 2 * pad, draw), high, pad


@functools.lru_cache(maxsize=STEPS + 2)
def _mark(step: int) -> tuple:
    """The mark at one step of its beat (0 = at rest), with the small shadow it throws on the capsule."""
    side = MARK + 24
    if bar.sky() is None:   # no picture of the sky: a plain dot, as on the bar
        def dot():
            bar._white(0.8).setFill()
            NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(side / 2 - 7, side / 2 - 7, 14, 14)).fill()
        return _picture(side, side, dot)
    return _picture(side, side, lambda: bar.draw_mark(side / 2, side / 2, MARK, step / STEPS, 1.0, 0.35, 1.0))


@functools.lru_cache(maxsize=64)
def _note(text: str, tone: str) -> tuple:
    """A small capsule for the line about the face, or for a warning."""
    ink = {"good": GREEN, "bad": RED, "warn": AMBER}[tone]
    label = bar._text(text, _font(13.5, 0.3 if tone == "warn" else 0.2), bar._rgb(*ink))
    w, h = int(label.size().width) + 44, 30

    def draw():
        bar._rgb(*bar.BODY, 0.88).setFill()
        bar._round(0, 0, w, h, h / 2).fill()
        bar._white(0.16).setStroke()
        rim = bar._round(0.5, 0.5, w - 1, h - 1, h / 2 - 0.5)
        rim.setLineWidth_(1)
        rim.stroke()
        bar._rgb(*ink).setFill()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(12, h / 2 - 4, 8, 8)).fill()
        label.drawAtPoint_((28, h / 2 - label.size().height / 2))

    return _picture(w, h, draw)


def _lay(view: np.ndarray, piece: tuple, x: int, y: int) -> None:
    """Lay a kept piece (see _picture) over the view at (x, y), cut to what fits."""
    ink, rest = piece
    h, w = view.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + ink.shape[1], w), min(y + ink.shape[0], h)
    if x1 <= x0 or y1 <= y0:
        return
    under = view[y0:y1, x0:x1].astype(np.uint16)
    under *= rest[y0 - y:y1 - y, x0 - x:x1 - x]
    under >>= 8
    view[y0:y1, x0:x1] = under.astype(np.uint8) + ink[y0 - y:y1 - y, x0 - x:x1 - x]


_drawn = {"marks": 0}


def _ahead(texts: tuple, w: int) -> None:
    """Between takes, draw a little of what the next take will need (its capsule, the mark's turn) and keep it, so
    that no frame of a take waits on drawing."""
    if _drawn["marks"] < STEPS:
        _mark(_drawn["marks"])
        _drawn["marks"] += 1
    elif len(texts) == 3:
        _capsule((texts[0], texts[1], FILMING), "rec", w)


def compose(view: np.ndarray, lines, color, face_px: int, warn: str = "", now: float | None = None) -> np.ndarray:
    """The window's picture: the (already mirrored) camera frame with the capsule, the mark and the notes over it."""
    h, w = view.shape[:2]
    state = "rec" if tuple(color) == REC else "intro" if tuple(color) == INTRO else "ready"
    texts = tuple(text for text, _ in lines)
    capsule, high, pad = _capsule(texts, state, w)
    if state != "rec":
        _ahead(texts, w)
    _lay(view, capsule, EDGE - pad, TOP - pad)
    step = 0
    if state == "rec":   # the frame of the mark turns a sixth with every beat, at the pace the bar has while a key is held
        now = time.time() if now is None else now
        step = int((now * bar.TEMPO["hold"] / 60) % 1 * STEPS)
    mark = _mark(step)
    _lay(view, mark, EDGE + 58 - (MARK + 24) // 2, TOP + high // 2 - (MARK + 24) // 2)
    ok = face_px >= 200
    face = _note("no face" if not face_px else f"face {face_px}px" + ("" if ok else "  - come closer"), "good" if ok else "bad")
    _lay(view, face, EDGE, h - 24 - face[0].shape[0])
    if warn:
        _lay(view, _note(warn, "warn"), EDGE, h - 24 - face[0].shape[0] - 40)
    return view

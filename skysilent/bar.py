"""The floating bar: `skysilent go --bar`.

Hold right Option and mouth a command. Let go, and the lip readers' guesses appear woven into one line: a word
they all read is bright, a word fewer of them read is fainter, and where they read different words the place
turns from one word to the next (or, with --stack, the others stand small below and above the line). A soft
light passes over the line while it is worked on. Under the bar a small capsule names each reader, with a small
dithered tile that fills in when it has answered (or the model's own picture, if one lies in logos/). The model
is named in a capsule too, or at the end of the bar (--model-at). When GPT-6.3 has made its sentence every place
settles on its word, left to right;
a word no reader had comes in in the accent colour, so it shows which words are GPT's own. Then the sentence
goes out (see _send), or waits for a tap with --confirm. Hold right Option again to say it again: the new take
replaces the old one. The bar is only as wide as what is written in it. How the line is made is in weave.py,
which needs no screen.

The bar is a panel above the other windows that never takes the keyboard and lets clicks through, so Skydive
(or whatever is in front) keeps the focus. Only the camera is opened, never the microphone. The camera and the
lip readers each run on a thread of their own. What is shown is one dictionary, layout(), which needs no screen.

The bar is almost black: the system's glass (Liquid Glass on macOS 26, a dark blur before that) under a tint
so deep that only a trace of what is behind comes through, a hairline rim lit from above, and a shadow in two
layers. The light says what is going on: while you hold the key the rim and a glow take the colour of the trace
and follow your lips; while the readers and GPT work, a soft light passes over the words "Reading lips…"; the
rim brightens for a moment when the sentence arrives.

The mark is a hexagonal window on a sky. While nothing happens it stands alone, with no bar round it, and
breathes. At work its frame turns a sixth with every beat while the clouds stay level, and the beat says what is
going on: 24 a minute while you hold the key, 40 while the lips are read, 72 while GPT combines. With Reduce
Motion on, nothing moves.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import functools
import hashlib
import json
import math
import pathlib
import queue
import re
import signal
import threading
import time

import cv2
import objc
import Quartz
from AppKit import (NSAffineTransform, NSAppearance, NSApplication, NSApplicationActivationPolicyAccessory, NSAttributedString, NSBackingStoreBuffered,
                    NSBezierPath, NSBitmapImageRep, NSCalibratedRGBColorSpace, NSColor, NSColorSpace, NSEvent, NSFont, NSFontAttributeName,
                    NSForegroundColorAttributeName, NSGradient, NSGraphicsContext, NSImage, NSMakeRect, NSMakeSize, NSMutableAttributedString,
                    NSPanel, NSRectFillUsingOperation, NSScreen, NSShadow, NSTimer, NSView, NSVisualEffectView, NSWorkspace)
from PyObjCTools import AppHelper

from . import combine, nod, takes, versions, weave
from .go import _push, decide
from .keys import Keys
from .paths import FACE_MODEL
from .record import POST_ROLL, ask_permission, open_camera
from lipflow.face import FaceTracker, mouth_rois
from lipflow.vsr import LipReader

# Sizes in points at scale 1, taken from the design: a capsule 42 high, text 14, reader rows 26 high with text 12.
W_IDLE, W_HOLD, W_FULL = 42, 208, 640   # the mark alone; while filming; the widest the bar gets
W_LEAST = 120                           # and the narrowest, once something is written in it
HEIGHT = 220    # the tallest the bar gets (the window is made this high once)
CHIP_GAP, CHIP_H = 6, 20  # under the bar: the capsules that name the readers and the model, and how far below it they are
LOGOS = pathlib.Path(__file__).with_name("logos")  # a model's own picture, if you have put one there (see logos/README.md)
TILE = 6        # a model without a picture gets a tile of this many cells a side, a small dithered gradient
BAYER = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))  # the order in which a dither's cells come on
# which way a tile's gradient runs: (across 0..1, down 0..1) -> how bright, 0..1. One per model, so that they differ.
GRADIENTS = (lambda u, v: (u + 1 - v) / 2,                                                  # up to the right
             lambda u, v: 1 - min(1.0, math.hypot(u - 0.5, v - 0.5) / 0.6),                 # out of the middle
             lambda u, v: 1 - v,                                                            # upwards
             lambda u, v: 1 - min(1.0, abs(math.hypot(u - 0.5, v - 0.5) - 0.34) / 0.3),     # a ring
             lambda u, v: u,                                                                # to the right
             lambda u, v: (u + v) / 2)                                                      # down to the right
PAD = 40        # clear room around the bar inside its window, for the shadow and the glow
GAP = 40        # between the bar and the bottom of the screen (or the Dock): room for the capsules under it
BARS = 24       # how many frames of lip opening the trace shows
OPEN = 0.25     # inner-lip gap over mouth width that fills the trace: the widest in recorded takes was 0.18 to 0.30
MAX_TAKE = 30   # seconds: a key that never comes up must not fill the memory with frames
SHORTEST = 0.5  # seconds: less than this is not a command
ACCENT = (0x7C, 0xC4, 0xFF)
BODY = (0x10, 0x12, 0x11)   # the bar's colour: nearly black, a touch warm
DEEP = 0.88                 # how much of the body is that colour when the glass is behind it; the rest is the glass
FRESH = (0xF3, 0xFB, 0xFF)  # the newest bars of the trace: nearly white, the older ones fall back to the accent
SKY = pathlib.Path(__file__).with_name("sky.png")   # the sky in the mark; without the file a dot stands in for the mark
MARK_IDLE, MARK_BAR = 46, 30   # how wide the mark is alone, and at the left end of the bar
TEMPO = {"hold": 24, "reading": 40, "combining": 72}  # beats a minute by stage; each beat turns the mark's frame a sixth
TURN = 0.6                     # the share of a beat the frame spends turning; it rests for what is left
SWAY = 4.0                     # degrees the clouds tip while the frame turns round them
BREATH = (4.0, 0.035)          # alone, the mark swells and shrinks: seconds for one breath, and by how much

# Right Option and right Command by key code, and the bits macOS sets for the left and right keys.
RIGHT_OPTION, RIGHT_COMMAND = 61, 54
SHIFT, CONTROL, OPTION, COMMAND = 1 << 17, 1 << 18, 1 << 19, 1 << 20
L_CMD, R_CMD, L_ALT, R_ALT = 0x08, 0x10, 0x20, 0x40
FLAGS_CHANGED, KEY_DOWN = 12, 10  # NSEvent types
WRAP, CUT = 1 << 0, 1 << 5        # NSString drawing: use the rectangle as lines; end the last line with an ellipsis


def layout(s: dict) -> dict:
    """What the bar shows for a state. Stages: idle, hold, reading, combining, result, sent, note.

    While the readers answer, their first guesses are woven into one line ("weave": who said what, in the order they
    answered, and when); under the bar a capsule names each reader ("chips"). Once the sentence is there the line
    settles into it. The model is named in one of three places (s["model_at"]): "row", a capsule after the readers';
    "alone", the only capsule once it combines, the readers' gone; "line", at the right end of the bar while it
    combines. How long it all took is not on the bar: nobody using it needs to know.
    All of it is plain data: nothing here needs a screen."""
    stage = s.get("stage", "idle")
    at_work = stage in ("reading", "combining", "result", "sent")
    rows = s.get("rows", []) if at_work else []
    order, times = s.get("order"), list(s.get("at", []))
    if order is None:  # a state written by hand: the readers that have answered, as they are listed
        order = [i for i, (_, guess) in enumerate(rows) if guess is not None]
    said, at = [], []
    for n, i in enumerate(order):
        if i < len(rows) and rows[i][1]:  # a reader that found nothing has answered, and adds no word
            said.append((i, rows[i][1]))
            at.append(times[n] if n < len(times) else 0.0)
    text = s.get("text", "") if stage in ("result", "sent") else ""
    woven = {"said": tuple(said), "total": len(rows), "at": tuple(at), "text": text, "end_at": s.get("final_at"), "stack": bool(s.get("stack"))} if said else None
    # Under the bar, a small capsule for each reader and one for the model: a reader's lights up when it has answered
    # (when = at which moment), the model's while it combines. They come when the reading begins and go when the sentence is there.
    when = {i: (times[n] if n < len(times) else 0.0) for n, i in enumerate(order)}
    place = s.get("model_at", "row") if s.get("model") else "row"
    chips = ({"readers": [(who, guess is not None, when.get(i)) for i, (who, guess) in enumerate(rows)],
              "model": "" if place == "line" else s.get("model", ""), "alone": place == "alone",
              "at_work": stage == "combining", "since": s.get("began"),
              "mixing": s.get("mix_at", 0.0) if stage in ("combining", "result", "sent") else None,   # since when the model combines
              "left": s.get("final_at") if stage in ("result", "sent") else None}
             if rows else None)
    # a sentence that goes out by itself is on the bar for a moment only before "Sent" takes its place: the bar keeps its width for it
    goes = bool(s.get("send")) and not s.get("confirm")
    keep_w = stage == "result" and bool(rows) and goes
    line, tone, meta = "", "soft", []
    # What stands at the right end. The model's name, when its place is the line: in the accent colour while it combines.
    named = [("model", s["model"], "accent" if stage == "combining" else "soft")] if place == "line" and rows else []
    if s.get("confirm"):  # the sentence waits for a tap
        waits = [("key", "⌥"), ("text", "send" if s.get("send") else "dry run", "soft"), ("key", "⌘"), ("text", "cancel", "soft")]
    else:                 # a dry run says so; a sentence on its way says nothing
        waits = [] if s.get("send") else [("text", "dry run", "soft")]
    sent = [("check",), ("text", "Typed" if s.get("where") == "cursor" else "Sent to Skydive", "accent")]
    if stage == "reading":
        line = "" if woven else "Reading lips…"
    elif stage == "combining":
        line, meta = "" if woven else "Combining…", named
    elif stage == "result":
        line, tone, meta = s.get("text", ""), "bright", named + waits
    elif stage == "sent":
        line, tone, meta = s.get("text", ""), "bright", sent
    elif stage == "note":
        line = s.get("note", "")
    # What will stand there later in this take. The words leave room for it from the start, so that they are not
    # broken into lines anew at the moment it comes.
    ahead = ([named + waits] + ([sent] if s.get("send") else [])) if at_work else []
    return {"stage": stage, "width": W_IDLE if stage == "idle" else W_HOLD if stage == "hold" else W_FULL, "weave": woven, "chips": chips,
            "keep_width": keep_w, "ahead": [items for items in ahead if items],
            "line": line, "tone": tone, "meta": [m for m in meta if m[0] != "text" or m[1]],
            "bars": [max(0.0, min(1.0, v)) for v in list(s.get("trace", []))[-BARS:]], "clock": f"0:{min(59, int(s.get('held', 0))):02d}",
            "mark": "accent" if stage == "hold" else "bright" if s.get("face", True) else "ring", "beat": TEMPO.get(stage, 0)}


def _rgb(r, g, b, a=1.0):
    return NSColor.colorWithSRGBRed_green_blue_alpha_(r / 255, g / 255, b / 255, a)


def _white(a):
    return _rgb(255, 255, 255, a)


def _tones():
    return {"bright": _white(1), "soft": _white(0.8), "dim": _white(0.55), "accent": _rgb(*ACCENT)}


def _text(string, font, color):
    return NSAttributedString.alloc().initWithString_attributes_(string, {NSFontAttributeName: font, NSForegroundColorAttributeName: color})


def _round(x, y, w, h, r):
    return NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), r, r)


def _shadow(color, blur, dy):
    s = NSShadow.alloc().init()
    s.setShadowColor_(color)
    s.setShadowBlurRadius_(blur)
    s.setShadowOffset_(NSMakeSize(0, dy))
    s.set()


def pose(phase: float) -> tuple[float, float]:
    """The mark at phase 0..1 of a beat: (degrees its frame has turned, counter-clockwise; degrees its clouds tip,
    clockwise). The frame turns a sixth in the first TURN of the beat, easing in and out, and then rests: a hexagon
    a sixth further on looks as it did, so every beat starts and ends in the same picture. The clouds swing with
    the turn and are level again when it ends. This is the motion drawn for the mark, sampled, with no state."""
    u = min(1.0, max(0.0, phase / TURN))
    if u in (0.0, 1.0):
        return 0.0, 0.0
    t = u + 0.34 * u * (1 - u)
    return (60 * t ** 3 * (10 + t * (6 * t - 15)),
            SWAY * math.sin(2 * math.pi * u) * math.sin(math.pi * u) ** 2 * (2.59 - 2 * u) * 0.795018858)


_made = {}


def sky():
    """The picture of the sky in the mark, read once; None when the file is not there."""
    if "sky" not in _made:
        _made["sky"] = NSImage.alloc().initWithContentsOfFile_(str(SKY)) if SKY.exists() else None
    return _made["sky"]


# One corner of the mark's frame in a square of 1024 with y down: where the straight side ends, the two handles of
# the curve, where the next side begins. The other five are this one turned on about the middle, a sixth at a time.
CORNER = ((353.485820, 146.756973), (395.790160, 108.758304), (455.153030, 96.215183), (509.213012, 113.852481))


def _sides():
    """The six corners of the frame, each as (end of a side, handle, handle, start of the next side)."""
    for i in range(6):
        c, d = math.cos(i * math.pi / 3), math.sin(i * math.pi / 3)
        yield [(512 + (x - 512) * c - (y - 512) * d, 512 + (x - 512) * d + (y - 512) * c) for x, y in CORNER]


def hexagon():
    """The mark's frame: a regular hexagon with soft corners, a little tilted, 812 high in its square of 1024."""
    if "hexagon" not in _made:
        path = NSBezierPath.bezierPath()
        for i, (end, one, two, start) in enumerate(_sides()):
            path.lineToPoint_(end) if i else path.moveToPoint_(end)
            path.curveToPoint_controlPoint1_controlPoint2_(start, one, two)
        path.closePath()
        _made["hexagon"] = path
    return _made["hexagon"]


class Mark:
    """The mark as layers, for the window: the frame is a mask that turns, the sky a picture under it, and below
    them a shadow. Turning and breathing are then the graphics card's work and cost the processor next to nothing,
    which matters while the lip readers want it. set() shows the same picture draw_mark() draws."""

    def __init__(self, scale: float = 2.0):
        path = Quartz.CGPathCreateMutable()
        for i, (end, one, two, start) in enumerate(_sides()):
            (Quartz.CGPathAddLineToPoint if i else Quartz.CGPathMoveToPoint)(path, None, *end)
            Quartz.CGPathAddCurveToPoint(path, None, *one, *two, *start)
        Quartz.CGPathCloseSubpath(path)
        square = ((0, 0), (1024, 1024))
        self.box = Quartz.CALayer.layer()        # the mark's own square of 1024, y down as in draw_mark
        self.box.setBounds_(square)
        self.box.setGeometryFlipped_(True)
        self.box.setOpacity_(0.0)                # unseen until set() has given it its place and size: as made, it is 1024 points across
        self.shade = Quartz.CALayer.layer()      # nothing but a shadow in the shape of the frame
        self.shade.setFrame_(square)
        self.shade.setShadowPath_(path)
        self.shade.setShadowColor_(Quartz.CGColorCreateGenericRGB(0, 0, 0, 1))
        self.shade.setShadowRadius_(0.10 * 812)
        self.shade.setShadowOffset_((0, 0.07 * 812))
        self.shade.setShadowOpacity_(0.0)
        self.window = Quartz.CAShapeLayer.layer()
        self.window.setFrame_(square)
        self.window.setPath_(path)
        self.view = Quartz.CALayer.layer()       # what is seen through the window
        self.view.setFrame_(square)
        self.view.setMask_(self.window)
        self.sky = Quartz.CALayer.layer()
        self.sky.setFrame_(((-42, -42), (1108, 1108)))
        self.sky.setContents_(sky().CGImageForProposedRect_context_hints_(None, None, None)[0])
        self.sky.setMinificationFilter_("trilinear")  # the picture is shown far smaller than it is
        self.view.addSublayer_(self.sky)
        self.box.addSublayer_(self.shade)
        self.box.addSublayer_(self.view)
        for layer in (self.box, self.shade, self.window, self.view, self.sky):
            layer.setContentsScale_(scale)

    def set(self, x: float, y: float, across: float, phase: float = 0.0, alpha: float = 1.0, lift: float = 0.0):
        """Centre at (x, y) in the host layer, `across` wide, at `phase` of its beat."""
        turn, tip = pose(phase)
        Quartz.CATransaction.begin()
        Quartz.CATransaction.setDisableActions_(True)
        self.box.setPosition_((x, y))
        self.box.setTransform_(Quartz.CATransform3DMakeScale(across / 812, across / 812, 1))
        self.box.setOpacity_(alpha)
        turned = Quartz.CATransform3DMakeRotation(math.radians(-turn), 0, 0, 1)
        self.window.setTransform_(turned)
        self.shade.setTransform_(turned)
        self.shade.setShadowOpacity_(0.36 * lift)
        self.sky.setTransform_(Quartz.CATransform3DRotate(Quartz.CATransform3DMakeTranslation(3 * tip, 0, 0), math.radians(tip), 0, 0, 1))
        Quartz.CATransaction.commit()


def shown(width: float) -> float:
    """How much of the bar itself is there, 0..1: nothing while the mark stands alone, all of it once it has widened."""
    return min(1.0, max(0.0, (width - W_IDLE) / 40)) if sky() is not None else 1.0


def draw_mark(x: float, y: float, across: float, phase: float = 0.0, alpha: float = 1.0, lift: float = 0.0, k: float = 1.0):
    """The mark with its centre at (x, y), `across` wide: a window that turns over a sky that stays level.
    lift 0..1 = how much of a shadow it throws (it floats when it stands alone)."""
    turn, tip = pose(phase)
    NSGraphicsContext.saveGraphicsState()
    place = NSAffineTransform.transform()  # into the mark's own square of 1024, in which the window is 812 across
    place.translateXBy_yBy_(x, y)
    place.scaleBy_(across / 812)
    place.translateXBy_yBy_(-512, -512)
    place.concat()
    spin = NSAffineTransform.transform()
    spin.translateXBy_yBy_(512, 512)
    spin.rotateByDegrees_(-turn)
    spin.translateXBy_yBy_(-512, -512)
    window = spin.transformBezierPath_(hexagon())
    if lift > 0:  # only the shadow: what falls outside the window
        NSGraphicsContext.saveGraphicsState()
        outside = NSBezierPath.bezierPathWithRect_(NSMakeRect(-512, -512, 2048, 2048))
        outside.appendBezierPath_(window)
        outside.setWindingRule_(1)
        outside.addClip()
        _rgb(0, 0, 0).setFill()
        for strength, blur, drop in ((0.30, 0.20, 0.09), (0.22, 0.04, 0.02)):
            _shadow(_rgb(0, 0, 0, strength * lift * alpha), blur * across * k, -drop * across * k)
            window.fill()
        NSGraphicsContext.restoreGraphicsState()
    window.addClip()
    sway = NSAffineTransform.transform()
    sway.translateXBy_yBy_(512 + 3 * tip, 512)
    sway.rotateByDegrees_(tip)
    sway.translateXBy_yBy_(-512, -512)
    sway.concat()
    NSGraphicsContext.currentContext().setImageInterpolation_(3)  # high: the picture is drawn far smaller than it is
    sky().drawInRect_fromRect_operation_fraction_respectFlipped_hints_(NSMakeRect(-42, -42, 1108, 1108), NSMakeRect(0, 0, 0, 0), 2, alpha, True, None)
    NSGraphicsContext.restoreGraphicsState()


_widths = {}


def _width(word: str, size: float) -> float:
    """How wide a word is in the system's type at a size; asked often, so remembered."""
    if (word, size) not in _widths:
        if len(_widths) > 4000:
            _widths.clear()
        _widths[word, size] = _text(word, NSFont.systemFontOfSize_(size), _white(1)).size().width
    return _widths[word, size]


@functools.lru_cache(maxsize=16)
def _woven(said: tuple, total: int, text: str, room: float, room_end: float, stack: bool) -> dict:
    """The woven line for what the readers said so far and, once it is there, the sentence: its plan, and how much
    room it needs. Asked every frame with the same words, so remembered."""
    plan = weave.plan([(who, guess.split()) for who, guess in said], text.split() if text else None)
    return {"plan": plan, **weave.extent(plan, total, _width, room, room_end, stack)}


def named(model: str) -> str:
    """A model's id the way its name is written: gpt-6.3-astra is GPT-6.3 Astra."""
    head, *rest = model.split("-")
    if head != "gpt" or not rest:
        return model
    return "GPT-" + rest[0] + "".join(" " + word.capitalize() for word in rest[1:])


@functools.lru_cache(maxsize=32)
def _logo(name: str):
    """The picture for a model, if there is one in skysilent/logos: a file called after the whole name
    (gpt-6-3-astra.svg) or after its first word (gpt.svg); svg, pdf or png. None when there is none."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    for stem in dict.fromkeys((slug, slug.split("-")[0])):
        for kind in ("svg", "pdf", "png"):
            if stem and (LOGOS / f"{stem}.{kind}").exists():
                image = NSImage.alloc().initWithContentsOfFile_(str(LOGOS / f"{stem}.{kind}"))
                if image is not None:
                    return image
    return None


def _stamp(image, x: float, y: float, across: float, alpha: float):
    """A picture in white, as it is on a dark ground: its shape is used and nothing else about it is changed."""
    cg = NSGraphicsContext.currentContext().CGContext()
    Quartz.CGContextSaveGState(cg)
    Quartz.CGContextSetAlpha(cg, alpha)
    Quartz.CGContextBeginTransparencyLayer(cg, None)
    rect = NSMakeRect(x, y, across, across)
    image.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(rect, NSMakeRect(0, 0, 0, 0), 2, 1.0, True, None)
    _white(1).setFill()
    NSRectFillUsingOperation(rect, 3)  # "source in": white, where the picture is
    Quartz.CGContextEndTransparencyLayer(cg)
    Quartz.CGContextRestoreGState(cg)


def designs(names) -> list[int]:
    """Which gradient each of these models' tiles gets: from its name, so that it is the same every time, and the
    next free one when two names would get the same."""
    taken = []
    for name in names:
        n = hashlib.md5(name.encode()).digest()[0] % len(GRADIENTS)
        while n in taken and len(taken) < len(GRADIENTS):
            n = (n + 1) % len(GRADIENTS)
        taken.append(n)
    return taken


def tile(design: int, level: float) -> list[list[bool]]:
    """Which cells of a tile are on: a gradient, dithered. level 0 is nearly empty, 1 is the whole picture; in
    between the cells come on in the order a dither fills them, so a tile that lights up does it grain by grain."""
    shade = GRADIENTS[design % len(GRADIENTS)]
    return [[shade((x + 0.5) / TILE, (y + 0.5) / TILE) * (0.3 + 0.9 * level) > (BAYER[y % 4][x % 4] + 0.5) / 16 for x in range(TILE)]
            for y in range(TILE)]


def _badge(name: str, x: float, y: float, on: float, alpha: float, ink: tuple, design: int):
    """What stands before a name in a capsule, 12 points across: the model's own picture if there is one, else its
    tile. on = 0 before the model has answered (or begun), 1 after."""
    logo = _logo(name)
    if logo is not None:
        return _stamp(logo, x, y, 12, (0.34 + 0.61 * on) * alpha)
    x, y, cell = round(x * 2) / 2, round(y * 2) / 2, 12 / TILE
    for j, row in enumerate(tile(design, on)):
        for i, lit in enumerate(row):
            _rgb(*ink, ((0.42 + 0.5 * on) if lit else 0.09) * alpha).setFill()
            NSBezierPath.fillRect_(NSMakeRect(x + i * cell, y + j * cell, cell - 0.5, cell - 0.5))


def _chips(c: dict, width: float, height: float, now: float, calm: bool):
    """The capsules under the bar, centred on it: for each reader its tile (or picture) and its name, faint until it
    has answered. The model's, in the accent colour once it combines, comes after an arrow in the same row, or
    ("alone") takes the readers' place when it begins, or is left out (its name is in the bar then). They come in
    one after the other when the reading begins and fade when the sentence is there."""
    f10 = NSFont.systemFontOfSize_(10.5)
    ease = lambda u: 1 - (1 - min(1.0, max(0.0, u))) ** 3
    past = lambda t, span: 1.0 if calm or t is None else ease((now - t) / span)   # how far something that began at t has come
    gone = 0.0 if c["left"] is None else past(c["left"], 0.3)
    if gone >= 1:
        return
    mix = 0.0 if c["mixing"] is None else past(c["mixing"], 0.3)     # 0 while the readers read, 1 once the model combines
    wide = lambda name: _text(name, f10, _white(1)).size().width + 31
    kinds = designs([who for who, *_ in c["readers"]] + [c["model"]])
    y = height + CHIP_GAP

    def chip(x, name, on, alpha, came, ink, design):
        w = wide(name)
        NSGraphicsContext.saveGraphicsState()
        move = NSAffineTransform.transform()
        move.translateXBy_yBy_(0, 4 * (1 - came))
        move.concat()
        _rgb(*BODY, 0.94 * alpha).setFill()
        _round(x, y, w, CHIP_H, CHIP_H / 2).fill()
        _white((0.10 + 0.08 * on) * alpha).setStroke()
        rim = _round(x + 0.5, y + 0.5, w - 1, CHIP_H - 1, CHIP_H / 2 - 0.5)
        rim.setLineWidth_(1)
        rim.stroke()
        _badge(name, x + 6, y + 4, on, alpha, ink, design)
        label = _text(name, f10, _rgb(*ink, (0.42 + 0.43 * on) * alpha))
        label.drawAtPoint_((x + 23, y + CHIP_H / 2 - label.size().height / 2))
        NSGraphicsContext.restoreGraphicsState()
        return w

    readers = [(who, past(when, 0.35) if done else 0.0, 1.0 if c["since"] is None else past(c["since"] + 0.05 * i, 0.25))
               for i, (who, done, when) in enumerate(c["readers"])]
    row = sum(wide(who) for who, *_ in readers) + 6 * max(0, len(readers) - 1)
    arrow = _text("→", f10, _white(0.3)).size()
    together = bool(c["model"]) and not c["alone"]
    x = (width - row - (6 + arrow.width + 6 + wide(c["model"]) if together else 0)) / 2
    # alone: when the model begins, the readers' capsules draw together towards the middle and go, and its own comes there
    fade, pull = (1 - gone) * ((1 - mix) ** 2 if c["alone"] else 1.0), 0.45 * mix if c["alone"] else 0.0
    for i, (who, on, came) in enumerate(readers):
        if fade * came > 0.01:
            chip(x + (width / 2 - x - wide(who) / 2) * pull, who, on, fade * came, came, (255, 255, 255), kinds[i])
        x += wide(who) + 6
    if together:
        came = 1.0 if c["since"] is None else past(c["since"] + 0.05 * len(readers), 0.25)
        sign = _text("→", f10, _white(0.3 * came * (1 - gone)))
        sign.drawAtPoint_((x, y + CHIP_H / 2 - arrow.height / 2))
        chip(x + arrow.width + 6, c["model"], mix, came * (1 - gone), came, ACCENT, kinds[-1])
    elif c["model"] and c["mixing"] is not None:
        came = past(c["mixing"] + 0.14, 0.3)
        if came > 0.01:
            chip((width - wide(c["model"])) / 2, c["model"], came, came * (1 - gone), came, ACCENT, kinds[-1])


def measure(m: dict) -> dict:
    """The strings of a layout set in type, the height the bar needs for them, and its width: no wider than what is
    written in it needs, up to the width the layout allows (beyond that the words wrap)."""
    tones, f14, f11 = _tones(), NSFont.systemFontOfSize_(14), NSFont.systemFontOfSize_(11)

    def set_in_type(items):
        return [(item, None if item[0] == "check" else _text(item[1], f11, _white(1) if item[0] == "key" else tones[item[2]])) for item in items]

    def across(pairs):  # a check is 12 wide, a key has a frame round it, a model's picture stands before its name
        return sum(12 if s is None else s.size().width + (10 if item[0] == "key" else 16 if item[0] == "model" and _logo(item[1]) is not None else 0)
                   for item, s in pairs) + 6 * max(0, len(pairs) - 1)

    meta = set_in_type(m["meta"])
    meta_w = across(meta)
    free = max([meta_w] + [across(set_in_type(items)) for items in m.get("ahead", [])])  # also for what comes later in this take
    room = max(40, m["width"] - 44 - 22)                    # the most the words can have
    text_w = max(40, room - (free + 4 if free else 0))      # less when something stands, or will stand, at the right end
    line = _text(m["line"], f14, tones[m["tone"]]) if m["line"] else None
    th = math.ceil(line.boundingRectWithSize_options_(NSMakeSize(text_w, 10000), WRAP).size.height) if line else 0
    wide = min(text_w, line.size().width) if line else 0.0
    woven = None
    if m.get("weave"):
        w = m["weave"]
        woven = _woven(w["said"], w["total"], w["text"], float(text_w), float(text_w), w["stack"])
        th, wide = math.ceil(woven["end_high" if w["text"] else "high"]), woven["end_wide" if w["text"] else "wide"]
    rowh = max(40, th + 22)
    hug = m["width"] if m["stage"] in ("idle", "hold") else min(m["width"], max(W_LEAST, math.ceil(44 + wide + (12 + meta_w + 14 if meta else 22))))
    return {"meta": meta, "meta_w": meta_w, "text_w": text_w, "room": text_w, "line": line, "th": th, "wide": wide, "woven": woven, "rowh": rowh, "h": rowh,
            "w": hug, "keep": bool(m.get("keep_width"))}


def draw(m: dict, width: float, height: float, k: float, w_px: float, h_px: float, fx: dict | None = None, glass: bool = False,
         mark: bool = True, part: tuple | None = None):
    """Draw layout m into the current context (top-left origin), at the bottom centre of an area w_px by h_px.

    width and height are the bar's size right now, on its way to what the layout needs; the content is anchored to
    the bottom. fx = {"t": seconds running, "level": lip opening 0..1, "since": seconds in this stage, "phase": where
    the mark is in its beat, "calm": no motion, "now": the clock the woven line's times are on, "rise": how far above
    the bar's bottom the middle of its content is right now}. Without "now" every word is where it ends up. glass = the system's
    glass is behind, so the body is only a tint; without it (pictures) the body is solid. mark = draw the
    mark too; the window shows it as layers of its own (Mark) and asks for the bar only. part = (left, top, right,
    bottom) in the bar's own points: all that has to be drawn again, when it is less than everything."""
    g, fx = measure(m), fx or {}
    move = NSAffineTransform.transform()
    move.translateXBy_yBy_((w_px - width * k) / 2, h_px - (PAD + height) * k)
    move.scaleBy_(k)
    move.concat()
    marked, there = sky() is not None, shown(width)
    if there > 0:  # the bar itself; on its way in or out it is see-through as a whole
        cg = NSGraphicsContext.currentContext().CGContext()
        if there < 1:
            Quartz.CGContextSaveGState(cg)
            Quartz.CGContextSetAlpha(cg, there)
            Quartz.CGContextBeginTransparencyLayer(cg, None)
        _bar(m, g, width, height, k, fx, glass, marked, part)
        if m["chips"]:
            _chips(m["chips"], width, height, fx.get("now", float("inf")), fx.get("calm", True))
        if there < 1:
            Quartz.CGContextEndTransparencyLayer(cg)
            Quartz.CGContextRestoreGState(cg)
    if marked and mark:
        across, alpha, lift = mark_now(m, width, fx.get("t", 0.0), fx.get("calm", True))
        draw_mark(21, height - fx.get("rise", g["rowh"] / 2), across, fx.get("phase", 0.0), alpha, lift, k)


def mark_now(m: dict, width: float, t: float, calm: bool) -> tuple[float, float, float]:
    """(how wide the mark is, how solid, how much shadow it throws). Alone it is large, floats and breathes; at the
    left end of the bar it is smaller and lies flat. It is faint while the camera sees no face."""
    there = shown(width)
    breath = 0.0 if calm else BREATH[1] * (1 - there) * math.sin(2 * math.pi * t / BREATH[0])
    return (MARK_IDLE + (MARK_BAR - MARK_IDLE) * there) * (1 + breath), 0.4 if m["mark"] == "ring" else 1.0, 1 - there


def _bar(m: dict, g: dict, width: float, height: float, k: float, fx: dict, glass: bool, marked: bool, part: tuple | None = None):
    """The bar without the mark: what falls outside it, its body and what is written in it, its rim. When only a
    piece well inside the bar is wanted, the shadows and the rim are left out: they are most of the work."""
    t, level, since, calm = fx.get("t", 0.0), fx.get("level", 0.0), fx.get("since", 9.0), fx.get("calm", True)
    stage, tones, accent = m["stage"], _tones(), _rgb(*ACCENT)
    f14 = NSFont.systemFontOfSize_(14)
    digits = NSFont.monospacedDigitSystemFontOfSize_weight_(12, 0)
    r = min(21.0, height / 2)
    shell = _round(0, 0, width, height, r)
    inside = part is not None and part[0] >= r and part[2] <= width - r and part[1] >= 1 and part[3] <= height - 1

    # 1. What falls outside the bar: its shadow, and while filming a glow that follows the lips.
    if not inside:
        NSGraphicsContext.saveGraphicsState()
        outside = NSBezierPath.bezierPathWithRect_(NSMakeRect(-PAD, -PAD, width + 2 * PAD, height + 2 * PAD))
        outside.appendBezierPath_(shell)
        outside.setWindingRule_(1)  # even-odd: everything but the bar itself
        outside.addClip()
        _rgb(0, 0, 0).setFill()
        for alpha, blur, drop in ((0.42, 26, 10), (0.28, 5, 2)):  # a wide soft shadow, and a tight one that sets the bar down
            _shadow(_rgb(0, 0, 0, alpha), blur * k, -drop * k)
            shell.fill()
        if stage == "hold":
            _shadow(_rgb(*ACCENT, 0.22 + 0.5 * level), 22 * k, 0)
            shell.fill()
        NSGraphicsContext.restoreGraphicsState()

    # 2. The body, a soft light across its top, and the content.
    NSGraphicsContext.saveGraphicsState()
    shell.addClip()
    _rgb(*BODY, DEEP if glass else 1.0).setFill()
    NSBezierPath.fillRect_(NSMakeRect(0, 0, width, height))
    NSGradient.alloc().initWithStartingColor_endingColor_(_white(0.045), _white(0)).drawFromPoint_toPoint_options_(
        (0, 0), (0, min(height, 24)), 0)
    down = NSAffineTransform.transform()
    down.translateXBy_yBy_(0, height - g["h"])
    down.concat()
    mid = g["h"] - fx.get("rise", g["rowh"] / 2)
    if not marked:  # no picture for the mark: a dot on a disc stands in, a ring while the camera sees no face
        _white(0.07).setFill()
        NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(7, mid - 14, 28, 28)).fill()
        mark = NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(17, mid - 4, 8, 8))
        if m["mark"] == "ring":
            _white(0.5).setStroke()
            mark.setLineWidth_(1.4)
            mark.stroke()
        else:
            (accent if m["mark"] == "accent" else _white(0.8)).setFill()
            mark.fill()
    if stage == "hold":  # how far the lips are apart, frame by frame, newest on the right
        for i, v in enumerate([0.0] * (BARS - len(m["bars"])) + m["bars"]):
            bh, new = 2 + 13 * v, (i / (BARS - 1)) ** 2
            _rgb(*(a + (b - a) * new for a, b in zip(ACCENT, FRESH)), 0.5 + 0.5 * i / (BARS - 1)).setFill()
            _round(44 + 4.5 * i, mid - bh / 2, 3, bh, 1.5).fill()
        clock = _text(m["clock"], digits, _white(0.7))
        size = clock.size()
        clock.drawAtPoint_((width - 14 - size.width, mid - size.height / 2))
    else:
        line, woven, reach = g["line"], g["woven"], 44 + g["wide"]   # reach: how far to the right the words go just now
        if woven:  # the readers' guesses in one line, and that line settling into the sentence
            w, now = m["weave"], float("inf") if calm else fx.get("now", float("inf"))
            runs = weave.frame(woven["plan"], w["at"], w["end_at"], now, w["total"], _width, g["room"], g["text_w"], w["stack"])
            # at work, a soft light passes over the line again and again, as over the words of something thinking
            light = ((t % 1.8) / 1.8) * (max(g["wide"], 120) + 160) - 80 if stage in ("reading", "combining") and now != float("inf") else None
            reach = 44 + max((run["x"] + run["w"] for run in runs if run["alpha"] >= 0.01), default=0.0)
            for run in runs:
                if run["alpha"] < 0.01:
                    continue
                a = run["alpha"] * (0.78 + 0.22 * run["calm"]) if now != float("inf") else run["alpha"]  # held back until the sentence is there
                ink = [255 + (v - 255) * run["own"] for v in ACCENT]  # a word no reader had here is GPT's own: accent first, then white
                font = f14 if run["size"] == 14 else NSFont.systemFontOfSize_(run["size"])
                if light is None:
                    word = _text(run["word"], font, _rgb(*ink, a))
                else:
                    word, n = NSMutableAttributedString.alloc().init(), len(run["word"])
                    for i, ch in enumerate(run["word"]):
                        glow = math.exp(-((run["x"] + (i + 0.5) / n * run["w"] - light) / 28.0) ** 2)
                        word.appendAttributedString_(_text(ch, font, _rgb(*ink, a + (1 - a) * 0.75 * glow)))
                word.drawAtPoint_((44 + run["x"], mid + run["y"] - word.size().height / 2))
        else:
            if line and stage in ("reading", "combining") and not calm:  # at work: a soft light passes over the words
                n, at = len(m["line"]), (t % 1.8) / 1.8
                line = NSMutableAttributedString.alloc().init()
                for i, ch in enumerate(m["line"]):
                    glow = math.exp(-((i - (at * (n + 10) - 5)) / 3.0) ** 2)
                    line.appendAttributedString_(_text(ch, f14, _white(0.5 + 0.5 * glow)))
            if line:
                line.drawWithRect_options_(NSMakeRect(44, mid - g["th"] / 2, g["text_w"], g["th"]), WRAP)
        # what stands at the right end is there as soon as the bar is wide enough for it beside the words as they are now
        x, fits = width - 14, min(1.0, max(0.0, (width - 14 - g["meta_w"] - reach - 2) / 8)) if g["meta"] else 1.0
        cg = NSGraphicsContext.currentContext().CGContext()
        Quartz.CGContextSaveGState(cg)
        Quartz.CGContextSetAlpha(cg, fits)
        Quartz.CGContextBeginTransparencyLayer(cg, None)
        for item, s in reversed(g["meta"]):
            if item[0] == "check":
                x -= 12
                tick = NSBezierPath.bezierPath()
                tick.moveToPoint_((x + 2.5, mid + 0.4))
                tick.lineToPoint_((x + 5, mid + 2.8))
                tick.lineToPoint_((x + 9.6, mid - 2.4))
                tick.setLineWidth_(1.6)
                tick.setLineCapStyle_(1)
                tick.setLineJoinStyle_(1)
                accent.setStroke()
                tick.stroke()
            elif item[0] == "key":
                size = s.size()
                x -= size.width + 10
                chip = _round(x + 0.5, mid - 7.5, size.width + 9, 15, 5)
                _white(0.34).setStroke()
                chip.setLineWidth_(1)
                chip.stroke()
                s.drawAtPoint_((x + 5, mid - size.height / 2))
            else:
                size = s.size()
                x -= size.width
                s.drawAtPoint_((x, mid - size.height / 2))
                logo = _logo(item[1]) if item[0] == "model" else None
                if logo is not None:  # the model's own picture before its name
                    x -= 16
                    _stamp(logo, x, mid - 6, 12, 0.92 if item[2] == "accent" else 0.7)
            x -= 6
        Quartz.CGContextEndTransparencyLayer(cg)
        Quartz.CGContextRestoreGState(cg)
    NSGraphicsContext.restoreGraphicsState()

    # 3. The rim, a hairline lit from above. While filming it takes the colour of the trace and follows the lips; it
    #    brightens for a moment when a sentence or a note arrives.
    if inside:
        return
    flash = max(0.0, 1 - since / 0.5) if stage in ("result", "sent", "note") and not calm else 0.0
    if stage == "hold":
        stops = [_rgb(*ACCENT, 0.40 + 0.45 * level), _rgb(*ACCENT, 0.14), _rgb(*ACCENT, 0.26 + 0.30 * level)]
    else:
        base = ACCENT if stage == "sent" else (255, 255, 255)
        stops = [_rgb(*base, 0.26 + 0.34 * flash), _rgb(*base, 0.07 + 0.2 * flash), _rgb(*base, 0.13 + 0.27 * flash)]
    NSGraphicsContext.saveGraphicsState()
    ring = _round(0, 0, width, height, r)
    ring.appendBezierPath_(_round(1, 1, width - 2, height - 2, max(0.0, r - 1)))
    ring.setWindingRule_(1)
    ring.addClip()
    NSGradient.alloc().initWithColors_atLocations_colorSpace_(stops, (0.0, 0.55, 1.0), NSColorSpace.sRGBColorSpace()).drawFromPoint_toPoint_options_(
        (0, 0), (0, height), 0)
    NSGraphicsContext.restoreGraphicsState()


def render(s: dict, k: float = 1.0, fx: dict | None = None, size: tuple | None = None):
    """The bar for state s as a bitmap at twice the size, with no window: for looking at it.
    size = (width, height) draws it on its way, at the size it has just then, in place of the size it is heading for."""
    m = layout(s)
    w, h = int((W_FULL + 2 * PAD) * k), int((HEIGHT + 2 * PAD) * k)
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, w * 2, h * 2, 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0)
    rep.setSize_(NSMakeSize(w, h))
    cg = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep).CGContext()
    Quartz.CGContextTranslateCTM(cg, 0, h)
    Quartz.CGContextScaleCTM(cg, 1, -1)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithCGContext_flipped_(cg, True))
    g = measure(m)
    draw(m, *(size or (g["w"], g["h"])), k, w, h, fx)
    NSGraphicsContext.restoreGraphicsState()
    return rep


def glass_view():
    """(the material behind the bar, whether it is Liquid Glass). Liquid Glass where the system has it (macOS 26),
    else the dark blur of a heads-up window. Kept dark whatever the system's appearance, so white text reads over
    any window."""
    try:
        view, liquid = objc.lookUpClass("NSGlassEffectView").alloc().initWithFrame_(NSMakeRect(0, 0, W_IDLE, W_IDLE)), True
    except objc.nosuchclass_error:
        view, liquid = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, W_IDLE, W_IDLE)), False
        view.setMaterial_(13)     # the heads-up material
        view.setBlendingMode_(0)  # blur what is behind the window
        view.setState_(1)         # stay active though the panel is never the key window
    view.setAppearance_(NSAppearance.appearanceNamed_("NSAppearanceNameDarkAqua"))
    return view, liquid


def _capsule(r: float):
    """A mask with round ends that stretches to any size: how a blur view gets its corners."""
    side = 2 * r + 1
    image = NSImage.alloc().initWithSize_(NSMakeSize(side, side))
    image.lockFocus()
    NSColor.blackColor().setFill()
    _round(0, 0, side, side, r).fill()
    image.unlockFocus()
    image.setCapInsets_((r, r, r, r))
    image.setResizingMode_(0)  # stretch the middle
    return image


def posted(e) -> bool:
    """True when a program made this key event and not the keyboard: such an event carries the program's process
    id, one from the keyboard carries none."""
    cg = e.CGEvent()
    return cg is not None and Quartz.CGEventGetIntegerValueField(cg, Quartz.kCGEventSourceUnixProcessID) != 0


def secure_input() -> bool:
    """True while macOS hides the keyboard from other programs: Terminal's Secure Keyboard Entry, a password field."""
    try:
        carbon = ctypes.CDLL(ctypes.util.find_library("Carbon"))
        carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool
        return bool(carbon.IsSecureEventInputEnabled())
    except (OSError, AttributeError, TypeError):
        return False


class BarView(NSView):
    def isFlipped(self):
        return True

    def drawRect_(self, rect):
        m = getattr(self, "m", None)
        if m:
            size, k = self.bounds().size, self.k
            left, top = (size.width - self.w * k) / 2, size.height - (PAD + self.h) * k
            part = ((rect.origin.x - left) / k, (rect.origin.y - top) / k,
                    (rect.origin.x + rect.size.width - left) / k, (rect.origin.y + rect.size.height - top) / k)
            draw(m, self.w, self.h, k, size.width, size.height, getattr(self, "fx", None), getattr(self, "on_glass", False),
                 mark=getattr(self, "draws_mark", True), part=part)


class App:
    def __init__(self, readers, names, combiner, cap, tracker, send: bool = False, scale: float = 1.0, confirm: bool = False,
                 where: str = "auto", enter: bool = False, stack: bool = False, model_at: str = "row", direct: bool = False,
                 post_roll: float = POST_ROLL, nods: bool = False):
        self.readers, self.names, self.combiner, self.cap, self.tracker, self.send, self.k = readers, tuple(names), combiner, cap, tracker, send, scale
        self.confirm = confirm  # False: holding the key is the whole gesture, and the sentence goes out as soon as it is there
        # where a sentence goes. "auto": into Skydive's own field and sent, when Skydive is on the screen; otherwise typed
        # where the cursor is, in any app, as a dictation app does. "skydive" and "cursor" name one of the two for good.
        # enter: also press Return after a sentence typed at the cursor (Skydive always gets its Return: that is the sending)
        self.where, self.enter = where, enter
        # direct: when the sentence goes to Skydive, nobody combines here. The readers' guesses go into its field in one
        # line and Skydive works out the sentence itself (combine.DIRECT). At the cursor the combiner is still asked.
        self.direct = direct and not confirm
        self.post_roll = post_roll  # how long the camera films on after the key is let go (--fast: half as long)
        # nods: a nod or a shake of the head while the key is held, lips shut, is a yes or a no for Skydive (nod.py).
        # No reader and no GPT is asked. And a take in which the lips did not move at all is not read.
        self.nods = nods and not confirm
        self.who, self.faces = versions.shown(self.names), versions.wants_faces(self.names)
        self.model = named(getattr(combiner, "model", ""))
        self.s = {"stage": "idle", "send": send, "confirm": confirm, "where": where, "face": True, "stack": stack, "model": self.model, "model_at": model_at}
        self.lock = threading.RLock()
        self.gen = 0          # goes up with every new take and every cancel: older results are dropped
        self.rec = None       # the take being filmed
        self.until = None     # (when, gen): go back to idle then, unless something newer happened
        self.busy = False     # a sentence is on its way into Skydive
        self.face, self.alive, self.dirty, self.calm = True, True, True, False
        self.jobs, self.keys = queue.Queue(), Keys()
        self.width, self.height, self.level = float(W_IDLE), float(W_IDLE), 0.0
        self.rise = 20.0  # how far above the bar's bottom the middle of its content is; eased like the size
        self.stage, self.since, self.t0 = "idle", 0.0, time.time()
        self.phase, self.tempo, self.last = 0.0, 0, None  # where the mark is in its beat; beats a minute; the last tick
        self.view = self.glass = self.mark = None
        self.want, self.odd = None, False  # the sizes the layout asks for; every other tick
        self.heard, self.listening, self.told = False, None, False  # any key heard yet; since when we listen; said so
        self.strangers = [0, 0]  # keys pressed by programs since the take began; how many of them carried Option

    # --- what the bar shows -------------------------------------------------------------------------------------

    def show(self, gen=None, rest=None, **kw) -> bool:
        """Change what the bar shows, from any thread. With gen: only if no newer take or cancel came since.
        rest = seconds after which the bar goes back to idle by itself."""
        with self.lock:
            if gen is not None and gen != self.gen:
                return False
            self.s.update(kw)
            self.until = (time.time() + rest, self.gen) if rest else None
            self.dirty = True
            return True

    def _hold(self, rec):
        """The press has lasted longer than a tap: it is a take, and it replaces whatever was showing."""
        if not rec["shown"]:
            rec["shown"] = True
            self.gen += 1
            self.show(stage="hold", trace=[], held=0.0)

    # --- the keys, on the main thread ---------------------------------------------------------------------------

    def key(self, name: str, pressed: bool, clean: bool = True, now: float | None = None):
        now = now or time.time()
        act = self.keys.press(name, now, clean) if pressed else self.keys.release(name, now)
        with self.lock:
            if act == "start":  # film from the first frame; whether it is a tap shows later
                self.rec = {"t": now, "ts": [], "grays": [], "anchors": [], "boxes": [], "open": [], "poses": [], "mouth": [], "stop_at": None, "shown": False}
                self.strangers = [0, 0]
            elif act == "abort":
                shown, self.rec = self.rec and self.rec["shown"], None
                if shown:
                    self.show(stage="idle")
            elif act == "stop" and self.rec:
                self._hold(self.rec)
                self.rec["stop_at"] = now + self.post_roll
                self.rec["strangers"] = tuple(self.strangers)
            elif act == "send":
                self.rec = None
                if self.confirm and self.s["stage"] == "result" and not self.busy:
                    if self.send:
                        self.busy = True
                        threading.Thread(target=self._send, args=(self.gen, self.s["text"]), daemon=True).start()
                    else:
                        print("Dry run, not sent:", self.s["text"], flush=True)
                        self.show(stage="note", note="Dry run: nothing was sent. Start with --send to send.", rest=3)
            elif act == "cancel":
                self.rec = None
                if self.s["stage"] != "idle":
                    self.gen += 1
                    self.show(stage="idle")
        return act

    def _event(self, e):
        # A key a program pressed is not yours. Skydive at work presses keys many times a second (playing a game, say),
        # and each of them used to count as "another key joined", which threw away the take you were just filming.
        # Only the keyboard itself counts. How many such keys came during a take is kept (never which).
        if posted(e):
            self.strangers[0] += 1
            self.strangers[1] += bool(e.modifierFlags() & OPTION)   # did it take on the Option you are holding?
            return
        if not self.heard:
            self.heard = True
            print("The keyboard is heard.", flush=True)
        if e.type() == FLAGS_CHANGED:
            code, flags = e.keyCode(), e.modifierFlags()
            held = {name for name, bit in (("option", R_ALT), ("command", R_CMD)) if flags & bit}
            self.keys.forget(held | {{RIGHT_OPTION: "option", RIGHT_COMMAND: "command"}.get(code)})  # this event's own key is handled below
            if code == RIGHT_OPTION:
                self.key("option", bool(flags & R_ALT), not flags & (SHIFT | CONTROL | COMMAND | L_ALT))
            elif code == RIGHT_COMMAND:
                self.key("command", bool(flags & R_CMD), not flags & (SHIFT | CONTROL | OPTION | L_CMD))
            else:
                self.key("other", True)
        elif e.type() == KEY_DOWN:
            self.key("other", True)

    def tick(self, now: float | None = None):
        """Sixty times a second on the main thread: follow the take, time out notes, ease the size, turn the mark, redraw."""
        if not self.alive:
            return self.close()
        now = now or time.time()
        dt, self.last = (min(0.1, max(0.0, now - self.last)) if self.last else 0.0), now
        if self.listening and not self.heard and not self.told and time.time() - self.listening > 20:
            self.told = True
            print(f"No key has been heard in 20 seconds. If you did press one since the bar appeared, macOS is keeping the keyboard from this "
                  f"program: switch {host()} on under System Settings > Privacy & Security > Accessibility, quit it completely and start again."
                  + (" Secure Keyboard Entry is also on right now (Terminal menu > Secure Keyboard Entry): turn it off." if secure_input() else ""),
                  flush=True)
        with self.lock:
            rec = self.rec
            if rec and not rec["shown"] and rec["stop_at"] is None and now - rec["t"] >= self.keys.tap:
                self._hold(rec)
            if rec and rec["shown"]:
                self.s.update(trace=rec["open"][-BARS:], held=min(now, rec["stop_at"] or now) - rec["t"])
                self.dirty = True
            if self.until and now >= self.until[0]:
                when, gen = self.until
                self.until = None
                if gen == self.gen and (self.rec is None or not self.rec["shown"]):
                    self.show(stage="idle")
            if self.s["face"] != self.face:
                self.s["face"], self.dirty = self.face, True
            m, dirty, self.dirty = layout(self.s), self.dirty, False
        if m["stage"] != self.stage:
            self.stage, self.since = m["stage"], now
        if dirty or self.want is None:
            self.want = measure(m)
        closing = m["weave"] is not None and m["weave"]["end_at"] is not None and now - m["weave"]["end_at"] < weave.CLOSE + weave.TINT + 1.0
        chips = m["chips"]  # the capsules under the bar move when they come, when a reader answers, when the model starts, and when they go
        moving = chips is not None and any(t is not None and now - t < 0.6 for t in [chips["since"], chips["left"], chips["mixing"]] + [when for *_, when in chips["readers"]])
        lively = m["stage"] in ("hold", "reading", "combining") or now - self.since < 0.6 or closing
        settled = True
        wide = max(float(self.want["w"]), self.width) if self.want["keep"] else float(self.want["w"])  # not narrower for the moment before "Sent"
        for what, goal in (("width", wide), ("height", float(self.want["h"])), ("rise", self.want["rowh"] / 2)):  # ease towards what the layout needs
            at = getattr(self, what)
            if at != goal:  # 0.077 s: a third of the way every thirtieth of a second
                setattr(self, what, goal if self.calm or abs(goal - at) <= 0.5 else at + (goal - at) * (1 - math.exp(-dt / 0.077)))
                lively, settled = True, False
        self.level += ((m["bars"][-1] if m["stage"] == "hold" and m["bars"] else 0.0) - self.level) * (1 - math.exp(-dt / 0.093))
        beat = 0 if self.calm else m["beat"]
        if beat:
            self.tempo = beat
        if beat or self.phase:  # the mark's frame turns with the beat; a turn that has begun is finished at the pace it had
            self.phase += dt * self.tempo / 60
            if self.phase >= (1 if beat else TURN):
                self.phase = self.phase % 1 if beat else 0.0
        if self.view is None:
            return
        k, size = self.k, self.view.bounds().size
        if self.mark is not None:  # the mark is layers: every tick, and it costs next to nothing
            self._mark(m, size.width, now - self.t0)
        self.odd = not self.odd
        if dirty or (lively and self.odd):  # the bar is drawn by the processor: when it changed, and thirty times a second at most
            self.view.m, self.view.w, self.view.h = m, self.width, self.height
            self.view.fx = {"t": now - self.t0, "level": self.level, "since": now - self.since, "phase": self.phase, "calm": self.calm,
                            "now": now, "rise": self.rise}
            self._place()
            if settled and not dirty and not moving and m["stage"] in ("reading", "combining") and now - self.since > 0.6:
                # only the words move: draw them again and nothing else (the woven line reaches across the bar)
                row = self.want["rowh"]
                across = self.width - 42 - 21 if self.want["woven"] or self.want["line"] is None else self.want["line"].size().width + 6
                self.view.setNeedsDisplayInRect_(NSMakeRect((size.width - self.width * k) / 2 + 42 * k, size.height - (PAD + row - 2) * k,
                                                            across * k, (row - 4) * k))
            else:
                self.view.setNeedsDisplay_(True)

    # --- the camera, on its own thread --------------------------------------------------------------------------

    def _camera(self):
        n, t0 = 0, time.time()
        while self.alive:
            ok, frame = self.cap.read()
            now = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            n += 1
            rec = self.rec
            if rec is None and n % 5:
                continue
            obs = self.tracker.detect(frame, int((now - t0) * 1000))
            self.face = obs is not None
            if rec is None:
                continue
            rec["ts"].append(now)
            rec["grays"].append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            rec["anchors"].append(obs.anchors if obs else None)
            rec["boxes"].append(takes.box(obs))
            rec["open"].append(obs.mouth_open / OPEN if obs else 0.0)
            rec["poses"].append(nod.pose(obs.pts) if obs else None)   # where the nose is against the eyes: for a nod or a shake
            rec["mouth"].append(obs.mouth_open if obs else None)
            if rec["stop_at"] is None and now - rec["t"] > MAX_TAKE:
                rec["stop_at"] = now
            if rec["stop_at"] and now >= rec["stop_at"]:
                with self.lock:
                    if self.rec is not rec:
                        continue
                    self.rec = None
                    self._taken(rec)

    def _taken(self, rec):
        """A take is over: too short, a nod or a shake of the head, lips that never moved, or a sentence for the readers."""
        held = rec["stop_at"] - self.post_roll - rec["t"]
        if held < SHORTEST:
            return self.show(stage="note", note="Too short. Hold right Option while you mouth the whole command.", rest=3)
        rec["head"] = nod.gesture(rec["poses"], rec["mouth"], held) if self.nods else None
        if rec["head"] == "still":  # nothing to read; the readers would make a sentence out of a shut mouth all the same
            keep("still", "", _rounded(nod.measure(rec["poses"], rec["mouth"])))
            return self.show(stage="note", note="Your lips did not move, and that was no clear nod or shake.", rest=3)
        if rec["head"] is None:
            self.show(stage="reading", rows=[(who, None) for who in self.who], text="", order=[], at=[], final_at=None, began=time.time(), mix_at=None)
        self.jobs.put((self.gen, rec))

    # --- the lip readers and GPT, on their own thread -----------------------------------------------------------

    def _reader(self):
        while True:
            gen, rec = self.jobs.get()
            if rec is None:
                return
            if gen != self.gen:  # cancelled, or said again, while it waited
                continue
            if rec.get("head"):
                self.answer(gen, rec["head"], nod.measure(rec["poses"], rec["mouth"]))
                continue
            t = time.perf_counter()
            idx = LipReader.resample(rec["ts"], len(rec["ts"]))
            rois = mouth_rois([rec["grays"][i] for i in idx], [rec["anchors"][i] for i in idx])
            if rois is None or len(rois) < 5:
                self.show(gen, stage="note", note="No face in that one. Try again.", rest=3)
                continue
            faces = takes.face_crops([rec["grays"][i] for i in idx], [rec["boxes"][i] for i in idx]) if self.faces else None
            self.read(gen, rois, faces, t, rec.get("strangers"))

    def read(self, gen: int, rois, faces=None, t: float | None = None, strangers: tuple | None = None) -> dict:
        """Mouth crops to a sentence in the bar. Each reader's row fills in when that reader is done.
        strangers = (keys programs pressed while the take was filmed, how many of them carried Option), for the log."""
        t = t or time.perf_counter()
        crop_s = time.perf_counter() - t

        def each(v, found):
            with self.lock:
                if gen == self.gen:
                    rows = list(self.s["rows"])
                    i = self.names.index(v.name)
                    rows[i] = (rows[i][0], found[0] if found else "")  # and the order they answered in, and when: the line builds from that
                    self.show(rows=rows, order=list(self.s.get("order") or []) + [i], at=list(self.s.get("at") or []) + [time.time()])

        more = {}
        if self.direct:  # where this sentence goes is asked while the readers read, so it costs them nothing
            went = {}

            def ask():
                went["where"] = self._where()
                self.show(gen, model="Skydive" if went["where"] == "skydive" else self.model)  # who works out the sentence: its capsule

            asking = threading.Thread(target=ask, daemon=True)
            asking.start()
            more["raw"] = lambda: (asking.join(), went.get("where") == "skydive")[1]
        r = decide(self.readers, self.combiner, rois, faces=faces, each=each, combining=lambda: self.show(gen, stage="combining", mix_at=time.time()), **more)
        total = time.perf_counter() - t
        direct = r["how"] == "direct"
        print(("Guesses for Skydive:  " if direct else "Read:  ") + (r["text"] or "(nothing)") + ("" if r["how"] in ("combined", "direct") else f"   [{r['how']}]"))
        keep("read", r["text"], {"how": r["how"], "seconds": round(total, 2), "first_guesses": [h[0] if h else "" for h in r["guesses"].values()],
                                 **({"keys_by_programs": strangers[0], "of_them_with_option": strangers[1]} if strangers and strangers[0] else {})})
        if strangers and strangers[0]:
            print(f"While you held the key, a program pressed {strangers[0]} keys ({strangers[1]} of them carried your Option). They were left out.")
        print(f"crop {crop_s:.1f} + lips {r['local_s']:.1f} + " + ("no GPT (Skydive works out the sentence)" if direct else f"GPT {r['cloud_s']:.1f}")
              + f" = {total:.1f} s after {self.post_roll} s of filming")
        for label, hyps in r["guesses"].items():
            print(f"   {label}: {' | '.join(hyps[:3])}")
        print(flush=True)
        if direct:
            if not any(h for hyps in r["guesses"].values() for h in hyps):
                self.show(gen, stage="note", note="Nothing was read. Try again.", rest=3)
            elif not self.send:
                self.show(gen, stage="note", note="Dry run: the guesses were not sent to Skydive.", rest=3)
            elif gen == self.gen:  # not when a newer take or a cancel came while this one was read
                self._send(gen, r["text"], "skydive", raw=True)
        elif r["text"]:
            shown = self.show(gen, stage="result", text=r["text"], final_at=time.time())  # how long it took is in the Terminal and the log
            if shown and self.send and not self.confirm:  # not when a newer take or a cancel came while this one was read
                self._send(gen, r["text"])
        else:
            self.show(gen, stage="note", note="Nothing was read. Try again.", rest=3)
        return r

    def answer(self, gen: int, head: str, how: dict | None = None):
        """A nod or a shake of the head while the key was held: Skydive gets a yes or a no, typed into its field like a
        sentence. No reader and no GPT is asked. Away from Skydive it means nothing, and nothing is typed."""
        text, name = nod.SAID[head], "A nod" if head == "nod" else "A shake of the head"
        print(f"{name}:  {text}", flush=True)
        keep(head, text, _rounded(how))
        if self._where() != "skydive":
            self.show(gen, stage="note", note=f"{name} is an answer for Skydive, and Skydive is not on the screen.", rest=3)
        elif not self.send:
            self.show(gen, stage="note", note=f"Dry run: {name.lower()} was seen, and \"{text}\" was not sent.", rest=3)
        elif self.show(gen, stage="result", rows=[], order=[], at=[], text=text, final_at=time.time(), mix_at=None):
            self._send(gen, text, "skydive")

    def _where(self) -> str:
        """Where a sentence goes right now: "skydive" (its own field, and sent) or "cursor" (typed in the app in front)."""
        from .adapters import skydive
        return self.where if self.where != "auto" else "skydive" if skydive.showing() else "cursor"

    def _send(self, gen: int, text: str, where: str | None = None, raw: bool = False):
        """raw: text is the readers' guesses in one line, not a sentence; Skydive's capsule lights when it has them."""
        from .adapters import cursor
        where = where or self._where()
        if where == "cursor":
            try:  # without Return a space follows, so that the next sentence does not run into this one
                p = cursor.push(text if self.enter else text + " ", press_return=self.enter)
            except RuntimeError as e:
                p = {"problem": str(e)}
        else:
            p = _push(text, True)
        done = p.get("sent_ms") or (where == "cursor" and p.get("accepted"))
        with self.lock:
            self.busy = False
            if done:
                self.show(gen, stage="sent", rest=1.8, where=where, **({"mix_at": time.time()} if raw else {}))
            elif p.get("accepted"):
                self.show(gen, stage="note", note="Written into Skydive, but Return did not send it.", rest=4)
            else:
                self.show(gen, stage="note", note=p.get("problem") or "Skydive did not take the text.", rest=4)
        said = (f"Typed into {p.get('typed_into')}: " if where == "cursor" else "Sent to Skydive: ") if done else "Not sent: "
        print(said + text + ("" if done else f"   {p}"), flush=True)
        keep(("typed" if where == "cursor" else "sent") if done else "not sent", text, {k: v for k, v in p.items() if k != "typed_into"})

    # --- the panel ----------------------------------------------------------------------------------------------

    def open(self, glass: bool = True):
        """Put the bar on the screen. It joins every Space, stays above full-screen apps, and ignores the mouse."""
        NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)  # no Dock icon, never in front
        self.calm = bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
        area = NSScreen.mainScreen().visibleFrame()
        w, h = (W_FULL + 2 * PAD) * self.k, (HEIGHT + 2 * PAD) * self.k
        rect = NSMakeRect(area.origin.x + (area.size.width - w) / 2, area.origin.y + GAP - PAD * self.k, w, h)
        self.panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(rect, 1 << 7, NSBackingStoreBuffered, False)  # borderless, non-activating
        self.panel.setLevel_(25)  # the status-item level: above ordinary windows and the Dock
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(NSColor.clearColor())
        self.panel.setHasShadow_(False)
        self.panel.setIgnoresMouseEvents_(True)
        self.panel.setHidesOnDeactivate_(False)
        self.panel.setCollectionBehavior_((1 << 0) | (1 << 4) | (1 << 6) | (1 << 8))  # all Spaces, stationary, not in Cmd+`, over full screen
        root = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        root.setWantsLayer_(True)
        if glass:  # the material first, the drawing over it
            self.glass, self.liquid = glass_view()
            self.mask_r = None
            root.addSubview_(self.glass)
        self.view = BarView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        self.view.m, self.view.w, self.view.h, self.view.k, self.view.on_glass = layout(self.s), self.width, self.height, self.k, glass
        root.addSubview_(self.view)
        if sky() is not None:  # the mark, over everything, as layers of its own
            host = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
            host.setWantsLayer_(True)
            root.addSubview_(host)
            self.mark = Mark(self.panel.backingScaleFactor())
            self._mark(layout(self.s), w, 0.0)   # in its place before the window shows, or it flashes across the window at full size
            host.layer().addSublayer_(self.mark.box)
            self.view.draws_mark = False
        self.panel.setContentView_(root)
        self._place()
        self.panel.orderFrontRegardless()
        self.timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(1 / 60, True, lambda timer: self.tick())

    def _mark(self, m: dict, across_window: float, t: float):
        """Put the mark's layers where the bar is right now: at its left end, or alone in the middle."""
        across, alpha, lift = mark_now(m, self.width, t, self.calm)
        self.mark.set(across_window / 2 + (21 - self.width / 2) * self.k, (PAD + self.rise) * self.k, across * self.k, self.phase, alpha, lift)

    def _place(self):
        """Keep the glass exactly under the bar as it changes size."""
        if self.glass is None:
            return
        k, r, there = self.k, min(21.0, self.height / 2), shown(self.width)
        self.glass.setHidden_(there <= 0)  # while the mark stands alone there is no bar, so no glass
        self.glass.setAlphaValue_(there)
        self.glass.setFrame_(NSMakeRect(((W_FULL + 2 * PAD) - self.width) * k / 2, PAD * k, self.width * k, self.height * k))
        if self.liquid:
            self.glass.setCornerRadius_(r * k)
        elif r != self.mask_r:
            self.mask_r = r
            self.glass.setMaskImage_(_capsule(r * k))

    def run(self):
        self.open()
        self.monitor = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_((1 << FLAGS_CHANGED) | (1 << KEY_DOWN), self._event)
        self.listening = time.time()
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._camera, self._reader)]
        for th in self.threads:
            th.start()
        # Control+C only sets a flag: Python runs this handler inside the next tick, and that tick closes down.
        signal.signal(signal.SIGINT, lambda *a: setattr(self, "alive", False))
        AppHelper.runEventLoop(installInterrupt=False)

    def close(self):
        """Stop the threads, give the camera back, take the bar off the screen and end the program."""
        self.timer.invalidate()
        self.jobs.put((0, None))
        self.threads[0].join(2)
        if self.cap is not None:
            self.cap.release()
        self.panel.orderOut_(None)
        print("Closed.", flush=True)
        AppHelper.stopEventLoop()


def _rounded(how: dict | None) -> dict:
    """How far the head and the lips moved, for the log: the numbers a nod is judged by."""
    return {k: round(v, 3) for k, v in (how or {}).items()}


def keep(what: str, text: str, more: dict | None = None) -> None:
    """One line for each sentence in data/live/bar.log: when, what was read, where it went or why not. No key is ever
    written down. It is how a session can be counted afterwards (so many said, so many sent) without anyone watching."""
    from .paths import DATA
    try:
        (DATA / "live").mkdir(parents=True, exist_ok=True)
        with open(DATA / "live" / "bar.log", "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "what": what, "text": text, **(more or {})}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def host() -> str:
    """The app macOS holds responsible for this program: the one it was started from."""
    import os
    return {"Apple_Terminal": "Terminal", "vscode": "Visual Studio Code", "iTerm.app": "iTerm", "WarpTerminal": "Warp",
            "ghostty": "Ghostty"}.get(os.environ.get("TERM_PROGRAM", ""), "the app this was started from")


def allowed(wait: bool, patience: float = 300.0) -> bool:
    """Is the app this was started from allowed under Accessibility? If not, have macOS ask, open the list, and say so.

    macOS gives the permission to the app a program is started from, so the bar started from Terminal needs Terminal
    switched on, and started from VS Code it needs VS Code. Writing into Skydive needs it, and so does seeing the other
    keys. wait=True stays until it is switched on (sending cannot work without it); wait=False goes on without it."""
    import subprocess
    import ApplicationServices
    if ApplicationServices.AXIsProcessTrusted():
        return True
    app = host()
    ApplicationServices.AXIsProcessTrustedWithOptions({"AXTrustedCheckOptionPrompt": True})  # the system's own dialog; it lists the app
    print(f"\n{app} is not allowed under System Settings > Privacy & Security > Accessibility. macOS is asking now: "
          f"open that list and switch {app} on (add it with + if it is not listed).", flush=True)
    if not wait:
        return False
    subprocess.run(["open", "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"], check=False)
    print("Typing a sentence for you needs it. The list is open; waiting here until it is on (Control+C gives up)...", flush=True)
    until = time.time() + patience
    while time.time() < until:
        if ApplicationServices.AXIsProcessTrusted():
            print("It is on.\n", flush=True)
            return True
        time.sleep(1.0)
    raise SystemExit(f"{app} is still not allowed under Accessibility. Switch it on, quit {app} completely, and start again.")


def run(camera: str = "auto", send: bool = False, names=None, model: str = "gpt-6.3-astra", effort: str = "low", tier: str | None = None,
        calib: str = "calib", scale: float = 1.0, confirm: bool = False, where: str = "auto", enter: bool = False, stack: bool = False,
        model_at: str = "row", direct: bool = False, post_roll: float = POST_ROLL, nods: bool = False):
    names = tuple(names or versions.DEFAULT)
    trusted = allowed(wait=send)
    if not trusted:
        print("Going on without it: this is a dry run and nothing is written anywhere. One thing is lost: keys typed while right "
              "Option is down are not seen, so a shortcut with right Option can start a take.\n", flush=True)
    ask_permission()
    print("Loading the lip readers...")
    readers = versions.load(names, calib=calib)
    combiner = combine.Combiner(model, effort, tier) if combine.key(must=not direct) else combine.Local()  # only --direct starts without a key
    combiner.warm()
    app = App(readers, names, combiner, open_camera(camera, window=False), FaceTracker(FACE_MODEL), send, scale, confirm, where, enter, stack, model_at, direct, post_roll, nods)
    typed = "typed where the cursor is, in whatever app is in front" + (", and Return is pressed" if enter else "")
    goes = "the readers' guesses go into Skydive as they are and Skydive works out the sentence" if direct else "the sentence goes into Skydive and is sent"
    after = ("the sentence waits on the bar" if confirm else "the sentence shows on the bar" if not send
             else goes if where == "skydive" else f"the sentence is {typed}" if where == "cursor"
             else f"{goes} if Skydive is on the screen (Listening, or Talk or type); if it is not, the sentence is {typed}")
    if direct:
        print("\nDirect: no GPT of ours when the sentence is for Skydive. Skydive has to be told once what these lines are: run\n"
              "  uv run skysilent instructions | pbcopy\nand paste into Skydive's settings > Custom instructions > Edit."
              + ("" if getattr(combiner, "model", "") else "\nNo OpenAI key here: a sentence typed at the cursor is one reader's first guess, "
                 "which is right far less often. With a key in .env GPT combines those."), flush=True)
    print("\nThe bar is at the bottom of the screen" + ("." if send else " (dry run: nothing is sent).")
          + f"\n  HOLD right Option   mouth a command while you hold it; let go when you are done, and {after}"
          + ("\n  tap right Option    send the sentence\n  tap right Command   drop it" if confirm else "")
          + (f"\n  HOLD it and NOD     lips shut: Skydive gets \"{nod.SAID['nod']}\"\n  HOLD it and SHAKE   your head, lips shut: Skydive gets "
             f"\"{nod.SAID['shake']}\"\n                      (only while Skydive is on the screen; try it first with: uv run skysilent nod)" if nods else "")
          + "\n  Control+C here      quit"
            "\nThis line appears at the first key you press anywhere: \"The keyboard is heard.\"\n", flush=True)
    if secure_input():
        print("Secure Keyboard Entry is on right now (Terminal menu > Secure Keyboard Entry, or a password field has the cursor). While it is "
              "on, macOS hides every key from other programs and the bar cannot hear right Option.\n", flush=True)
    app.run()

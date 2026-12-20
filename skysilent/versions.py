"""The lip readers whose guesses get combined. Different readers make different mistakes, and that is what the
combining model feeds on: one reader plus GPT-6.3 Astra got 43% of near-silent commands right, two 62%, seven about 70%.

What helps most is readers of different kinds, each tuned to the speaker: three models that were built and trained
in three different ways (Auto-AVSR, FLARE, BRAVEn) beat seven versions of one. A fourth, USR 2.0, comes from the
same authors as BRAVEn and added nothing to the three.

A tuned reader is stored in data/tuned/ as its difference from the public weights (8 to 25 MB for a LoRA one), and
is trained from the calib session the first time it is asked for. Reading drops when the place changes, so the
same sentences can be recorded again where you sit (`skysilent calibrate`, the second time it records calib2) and
used with `--calib calib2`. `--calib auto` takes the newest calibration that is there (calib_here).
"""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from . import calibrate, routes, takes
from .flare import tune as flare_tune
from .flare.reader import FlareReader
from .paths import DATA, MODELS
from lipflow.vsr import LipReader

TUNED = DATA / "tuned"
# name -> (public weights, recipe, seed, calib clips used, epochs)
SPECS = {
    "big": ("big", None, 0, 0, 0),
    "big, no LM": ("big no LM", None, 0, 0, 0),
    "small": ("small", None, 0, 0, 0),
    "flare": ("flare", None, 0, 0, 0),   # another model altogether: it also looks at the whole face
    "braven": ("braven", None, 0, 0, 0),  # a third kind: pretrained without labels, a plain Transformer
    "usr": ("usr", None, 0, 0, 0),        # a fourth: one network for lips and sound, trained on its own guesses too
    "tuned A": ("big", "lora", 0, 40, 8),
    "tuned B": ("big", "frontend", 0, 40, 6),
    "tuned C": ("big", "lora", 1, 32, 8),
    "tuned D": ("big", "lora", 2, 32, 8),
    "tuned E": ("small", "lora", 0, 40, 8),
    "flare tuned": ("flare", "lora", 0, 40, 8),
    "braven tuned": ("braven", "lora", 0, 40, 8),
    "usr tuned": ("usr", "lora", 0, 40, 8),
}
DEFAULT = ("big", "tuned A", "tuned B")
# What `--readers` also takes in place of a list of names.
SETS = {"trio": DEFAULT,
        "three": ("tuned A", "flare tuned", "braven tuned"),                      # one tuned reader of each kind
        "two": ("tuned A", "flare tuned"),                                        # what --fast reads with: without BRAVEn, the slowest
        "four": ("tuned A", "flare tuned", "braven tuned", "usr tuned"),          # and USR 2.0: no better so far
        "five": ("tuned A", "tuned D", "tuned E", "flare tuned", "braven tuned")}
KINDS = {"big": "Auto-AVSR", "big no LM": "Auto-AVSR", "small": "Auto-AVSR small", "flare": "FLARE", "braven": "BRAVEn", "usr": "USR 2.0"}
# How long a reader's search takes next to the others' (BRAVEn's large decoder longest, FLARE's shortest; measured on
# 30 sentences, 2026-12-19). The reader with the longest search is encoded first, so that its search starts first.
SEARCH = {"braven": 3, "usr": 3, "big": 2, "big no LM": 2, "small": 2, "flare": 1}
BRAVEN = MODELS / "braven_large" / "model.pt"
USR = MODELS / "usr2_large" / "model.pt"


def names(asked) -> tuple:
    """`--readers three` -> that set; `--readers big "flare tuned"` -> those two."""
    asked = tuple(asked)
    out = SETS[asked[0]] if len(asked) == 1 and asked[0] in SETS else asked
    unknown = [n for n in out if n not in SPECS]
    if unknown:
        raise SystemExit(f"No reader called {', '.join(unknown)}. Readers: {', '.join(SPECS)}. Sets: {', '.join(SETS)}.")
    return out


def shown(names) -> list[str]:
    """What the bar calls each reader: the kind of model, and its own name too when two are of one kind."""
    kinds = [KINDS[SPECS[n][0]] for n in names]
    return [k if kinds.count(k) == 1 else f"{k}, {n}" for k, n in zip(kinds, names)]


def wants_faces(names) -> bool:
    """FLARE also looks at the whole face, so its takes need the face crops."""
    return any(SPECS[n][0] == "flare" for n in names)


def calib_here() -> str:
    """What `--calib auto` stands for: the calibration recorded last (calib2, the one for another place, once all of
    it is there; else calib), and the 80 sentences of `more` with it when all of those are there too."""
    first = next((s for s in ("calib2", "calib") if takes.complete(s)), None)
    if first is None:
        raise SystemExit("No calibration yet. Double-click Calibrate.command (40 short sentences, about four minutes), "
                         "or run: uv run skysilent calibrate")
    return first + ("+more" if takes.complete("more") else "")


def _braven():
    if not BRAVEN.exists():
        raise SystemExit("The BRAVEn weights are not here. Run ./setup.sh (it downloads 2 GB once and keeps 1 GB). "
                         "Until then `--readers trio` works without them.")
    from .raven import RavenReader
    return RavenReader(BRAVEN)


def _usr():
    if not USR.exists():
        raise SystemExit("The USR 2.0 weights are not here. Run ./setup.sh --usr (it downloads 4 GB once and keeps 1 GB).")
    from .raven import RavenReader
    return RavenReader(USR)


BASES = {"big": lambda: routes.load_big(use_lm=True), "big no LM": lambda: routes.load_big(use_lm=False),
         "small": lambda: LipReader(beam_size=10, personal=False), "flare": lambda: FlareReader(beam_size=10),
         "braven": _braven, "usr": _usr}


@dataclass
class Version:
    name: str
    reader: LipReader
    tuned: bool
    front: str  # readers with the same front end can share its output: LoRA leaves the front end alone

    @property
    def cost(self) -> int:
        return SEARCH[SPECS[self.name][0]]

    @property
    def label(self) -> str:
        return f"LIPS, tuned to this speaker [{self.name}]" if self.tuned else f"LIPS [{self.name}]"


def _clips(seed: int, n: int, faces: bool = False, calib: str = "calib") -> list[dict]:
    """The clips a reader is tuned on: n of the calibration session, picked by its seed. "calib2+more" adds every
    clip of the further sessions named after the plus."""
    first, *further = calib.split("+")
    clips = [c for c in takes.load(first, faces=faces) if len(c["rois"]) >= 5]
    if len(clips) < 20:
        raise SystemExit(f"Tuned readers need the {first} session: skysilent record {first}")
    chosen = [clips[i] for i in np.random.default_rng(seed).permutation(len(clips))[:n]]
    for session in further:
        chosen += [c for c in takes.load(session, faces=faces) if len(c["rois"]) >= 5]
    return chosen


def _key(base: str, recipe: str, seed: int, epochs: int, clips: list[dict], calib: str = "calib") -> str:
    """Names the file a tuned reader is kept in. Two calibration sessions hold takes with the same names, so the
    session is part of it (left out for "calib", so readers tuned before there was a second one are still found)."""
    parts = [base, recipe, str(seed), str(epochs)] + ([calib] if calib != "calib" else []) + sorted(c["key"] for c in clips)
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def _one(name: str, log=print, calib: str = "calib") -> Version:
    base, recipe, seed, n, epochs = SPECS[name]
    reader = BASES[base]()
    if recipe is None:
        return Version(name, reader, False, base.split(" ")[0])
    clips = _clips(seed, n, faces=base == "flare", calib=calib)
    tune, put = (flare_tune.lora, flare_tune.apply_lora) if base == "flare" else (calibrate.lora, calibrate.apply_lora)
    path = TUNED / f"{name.replace(' ', '_')}_{_key(base, recipe, seed, epochs, clips, calib)}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if recipe == "lora":
            put(reader, saved)
        else:
            reader.model.load_state_dict(saved, strict=False)
    else:
        log(f"Tuning '{name}' to your face from {len(clips)} {calib} clips (once, then it is kept)...")
        t = time.perf_counter()
        if recipe == "lora":
            saved = tune(reader, clips, epochs=epochs, seed=seed)
        else:
            before = {k: v.detach().cpu().clone() for k, v in reader.model.state_dict().items()}
            calibrate.frontend(reader, clips, epochs=epochs)
            saved = {k: v.detach().cpu() for k, v in reader.model.state_dict().items() if not torch.equal(v.detach().cpu(), before[k])}
            reader.model.eval()
            reader.model.decoder.to(reader.device)
            reader.model.ctc.to(reader.device)
        TUNED.mkdir(parents=True, exist_ok=True)
        torch.save(saved, path)
        log(f"  done in {time.perf_counter() - t:.0f} s, kept as {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
    return Version(name, reader, True, name if recipe == "frontend" else base.split(" ")[0])


def load(names=DEFAULT, log=print, calib: str = "calib") -> list[Version]:
    out = [_one(n, log, calib) for n in names]
    warm = np.zeros((30, 96, 96), np.uint8)
    for v in out:  # the first pass compiles GPU kernels; nobody should wait for that on their first command
        if isinstance(v.reader, FlareReader):
            v.reader.read(warm, warm)
        else:
            routes.open_(v.reader, routes.sync(v.reader.encode(warm)), 5)
    return out


def guesses(versions: list[Version], rois: np.ndarray, nbest: int = 5, parallel: bool = True,
            faces: np.ndarray | None = None, each=None) -> tuple[dict, dict]:
    """({label: guesses, best first}, {"wall", "encode", "search"} in seconds).

    The encoders run on the GPU one after another, and the front end only once per distinct front end. The beam
    searches run on the CPU. With parallel=True each search begins the moment its own encoder is done, while the
    next reader's encoder runs, and the reader whose search takes longest is encoded first; the guesses are the
    same as one after another, only sooner (on 30 sentences the three readers took 0.9 s in place of 1.2).
    "encode" is the time until the last encoder was done, "search" what the searches still took after that.
    faces are the matching crops of the whole face; only FLARE uses them, and it reads the mouth alone when there
    are none. each(version, guesses) is called the moment a reader is done, from the thread that ran its search."""
    t0 = time.perf_counter()
    feats = {}

    def encode(v):
        if isinstance(v.reader, FlareReader):
            return v.reader.encode(rois, faces)
        if v.front not in feats:
            feats[v.front] = v.reader.frontend(rois)
        return routes.sync(v.reader.backend(feats[v.front]))

    def search(v, enc):
        found = v.reader.search(enc, nbest) if isinstance(v.reader, FlareReader) else routes.open_(v.reader, enc, nbest)
        if each:
            each(v, found)
        return found

    if parallel and len(versions) > 1:
        with ThreadPoolExecutor(len(versions)) as pool:
            jobs = {v.name: pool.submit(search, v, encode(v)) for v in sorted(versions, key=lambda v: -v.cost)}
            t1 = time.perf_counter()
            found = {v.name: jobs[v.name].result() for v in versions}
    else:
        encs = {v.name: encode(v) for v in versions}
        t1 = time.perf_counter()
        found = {v.name: search(v, encs[v.name]) for v in versions}
    t2 = time.perf_counter()
    return {v.label: found[v.name] for v in versions}, {"wall": t2 - t0, "encode": t1 - t0, "search": t2 - t1}

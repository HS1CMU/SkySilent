"""The chain behind the bar: the lip readers on this Mac guess, GPT-6.3 Astra combines the guesses (text only
leaves the Mac) or, with --direct, the guesses go on as they are, and the result goes into Skydive's text field."""
from __future__ import annotations

import time

from . import combine, versions


def decide(readers, combiner, rois, parallel: bool = True, faces=None, each=None, combining=None, raw=None) -> dict:
    """each(version, guesses) as each reader finishes and combining() before GPT is asked: the bar shows both.
    raw() is asked once the readers are done. True: nobody combines here, and the text is the guesses in one line
    (combine.line) for Skydive to work out the sentence itself."""
    found, t = versions.guesses(readers, rois, parallel=parallel, faces=faces, each=each)
    r = {"guesses": found, "local_s": t["wall"], "encode_s": t["encode"], "search_s": t["search"], "how": getattr(combiner, "how", "combined")}
    if raw and raw():
        return {**r, "text": combine.line(found), "cloud_s": 0.0, "how": "direct"}
    if combining:
        combining()
    t0 = time.perf_counter()
    try:
        r["text"], r["cloud_s"], r["usage"] = combiner(found)
    except Exception as e:  # no network, no credit, timeout: still give the best local guess, and say so
        r["text"], r["cloud_s"], r["how"] = combine.local(found), time.perf_counter() - t0, f"cloud failed, local guess ({str(e)[:80]})"
    return r


def _push(text: str, send: bool) -> dict:
    from .adapters import skydive
    try:
        return skydive.push(text, press_return=send)
    except (SystemExit, RuntimeError) as e:
        return {"problem": str(e)}

"""The sentences you record for calibration, and the sessions built from them."""
import random

from .paths import SCRIPT


def lines(name: str) -> list[str]:
    return [x.strip() for x in (SCRIPT / name).read_text().splitlines() if x.strip() and not x.startswith("#")]


# session -> (how to say it, passes over the prompts)
SESSIONS = {
    "calib": ("MOUTH IT, NO SOUND", 1),    # the 40 calibration sentences
    "calib2": ("MOUTH IT, NO SOUND", 1),   # the same 40 again, where you sit now: `--calib calib2`
    "more": ("MOUTH IT, NO SOUND", 1),     # 80 further sentences to tune on
}
# session -> (the file its sentences are read from, letter of the take keys)
FILES = {"calib": ("calibration.txt", "k"), "calib2": ("calibration.txt", "k"), "more": ("more.txt", "m")}


def prompts(session: str) -> list[dict]:
    """[{key, id, text}] in a fixed shuffled order, so a restarted session continues where it stopped."""
    _, passes = SESSIONS[session]
    name, letter = FILES[session]
    items = [{"id": f"{letter}{i + 1}", "text": t} for i, t in enumerate(lines(name))] if (SCRIPT / name).exists() else []
    out = []
    for p in range(passes):
        block = [dict(x, key=f"{x['id']}_{p + 1}") for x in items]
        random.Random(f"{session}{p}").shuffle(block)
        out += block
    return out

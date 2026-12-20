"""One sentence out of several readers' guesses, by a large language model. Only the guessed text leaves the Mac:
no picture and no sound. The key is read from OPENAI_API_KEY or from .env in the repo (which git ignores)."""
from __future__ import annotations

import http.client
import json
import os
import time

from .metrics import norm
from .paths import ROOT

HOST = "api.openai.com"
# The wording the published numbers were measured with. Change it and they have to be measured again. It also describes
# SOUND and LIPS+SOUND models, which SkySilent does not run: only LIPS guesses are ever sent.
INSTRUCTIONS = (
    "Someone said one short request to an AI assistant that operates their Mac (things like clicking a named item on screen, "
    "opening an app or a settings page, scrolling, or a longer free-form request such as searching the web or writing a note). "
    "They spoke with little or no sound. Several automatic models each produced guesses for this one request (best first, "
    "separated by \" | \").\n"
    "- LIPS models read only the mouth on video. They confuse sounds that look alike on the lips (p/b/m, f/v, t/d/n/l/s/z, k/g, "
    "ch/sh/j), often get short words wrong, and often get the beginning right and the end wrong or the reverse. Those marked "
    "\"tuned to this speaker\" are usually, but not always, more reliable.\n"
    "- A SOUND model is a speech recogniser that heard only the microphone. The sound was faint or imperfect, so it can mishear, "
    "drop words, or pick up another person talking nearby.\n"
    "- A LIPS+SOUND model used both.\n"
    "Work out the single most likely request the person actually said. You may pick one of the guesses or assemble a sentence "
    "from parts of several guesses if that is more plausible. Reply with only that request, lower case, no punctuation, nothing else.")


# The other way (`--direct`): no model of ours combines. The guesses go into Skydive in one line that begins with
# MARK, and Skydive, which is a GPT model and sees the screen, works out the sentence itself. It is told how once, in
# its own settings (Custom instructions), with the wording below: the same account of the readers as above, for a
# reader that also acts. `skysilent instructions` prints it. Measured on the real Skydive on 2026-12-19.
# The sentence that names the kinds of request (the same words as in INSTRUCTIONS) was added that evening, after the
# first measurement: Skydive fell behind GPT where the guesses were poor (short commands, no calibration).
MARK = "SKYSILENT"
DIRECT = (
    "Some of my messages are not typed by me. I speak to you silently and lip-reading software writes down what it sees. "
    f"Such a message starts with the word {MARK} and then gives the guesses of one or more lip-reading models (A, B, C) for ONE "
    "request I said: each model's guesses best first, separated by \" | \", the models separated by \" // \". "
    "What I said is one short request to you, the assistant that operates my Mac: things like clicking a named item on screen, "
    "opening an app or a settings page, scrolling, or a longer free-form request such as searching the web or writing a note. "
    "The models read only my mouth on video. They confuse sounds that look alike on the lips (p/b/m, f/v, t/d/n/l/s/z, k/g, "
    "ch/sh/j), often get short words wrong, and often get the beginning right and the end wrong or the reverse. "
    "Work out the single most likely request I actually said. You may pick one of the guesses or assemble a sentence from "
    "parts of several, and you may use what is on my screen to decide. First write that request on one line, then carry it out.")


def key(must: bool = True) -> str:
    """The OpenAI key. Without one: stop and say so, or "" when the caller can do without (must=False)."""
    k = os.environ.get("OPENAI_API_KEY")
    env = ROOT / ".env"
    if not k and env.exists():
        k = dict(l.strip().split("=", 1) for l in env.read_text().splitlines() if "=" in l).get("OPENAI_API_KEY")
    if not k and must:
        raise SystemExit("No OpenAI key. Put OPENAI_API_KEY=... in .env in this folder (git ignores it).")
    return (k or "").strip()


def sheet(guesses: dict) -> str:
    return "\n".join(f"- {label}: " + (" | ".join(h for h in hyps if h) or "(nothing)") for label, hyps in guesses.items())


def line(guesses: dict) -> str:
    """The guesses in one line, for a model that works out the sentence itself (Skydive, told how by DIRECT). One line,
    because a line break typed into a text field can send what is there."""
    return MARK + " " + " // ".join(f"{chr(65 + i)}: " + (" | ".join(h for h in hyps if h) or "(nothing)")
                                    for i, hyps in enumerate(guesses.values()))


def local(guesses: dict) -> str:
    """Without the cloud: the first guess of a tuned reader if there is one."""
    order = sorted(guesses, key=lambda label: "tuned" not in label)
    return next((guesses[l][0] for l in order if guesses[l] and guesses[l][0]), "")


class Local:
    """In a Combiner's place when there is no key (only `--direct` starts without one): a tuned reader's first guess."""
    model, how = "", "no key: a reader's first guess"

    def warm(self):
        pass

    def __call__(self, guesses: dict) -> tuple[str, float, dict]:
        return local(guesses), 0.0, {}


class Combiner:
    how = "combined"

    def __init__(self, model: str = "gpt-6.3-astra", effort: str = "low", tier: str | None = None, timeout: float = 20.0):
        self.model, self.effort, self.tier, self.timeout = model, effort, tier, timeout
        self.headers = {"Authorization": "Bearer " + key(), "Content-Type": "application/json"}
        self.conn = None

    def warm(self):
        """Open the connection now: the handshake costs a few tenths of a second that no command should pay."""
        self.conn = http.client.HTTPSConnection(HOST, timeout=self.timeout)
        self.conn.connect()

    def __call__(self, guesses: dict) -> tuple[str, float, dict]:
        """(sentence, seconds, usage). Raises on failure: the caller decides what to fall back to."""
        text, seconds, usage = self.ask(INSTRUCTIONS, sheet(guesses))
        return norm(text), seconds, usage

    def ask(self, instructions: str, text: str) -> tuple[str, float, dict]:
        """(the model's answer as it came, seconds, usage) for one piece of text under these instructions."""
        body = {"model": self.model, "instructions": instructions, "reasoning": {"effort": self.effort},
                "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}]}
        if self.tier:
            body["service_tier"] = self.tier
        t = time.perf_counter()
        for attempt in (0, 1):  # an idle connection may have been closed by the other side
            try:
                if self.conn is None:
                    self.warm()
                self.conn.request("POST", "/v1/responses", json.dumps(body), self.headers)
                resp = self.conn.getresponse()
                data = json.loads(resp.read())
                break
            except (http.client.HTTPException, OSError):
                self.conn = None
                if attempt:
                    raise
        if resp.status != 200:
            raise RuntimeError(f"OpenAI {resp.status}: {str(data.get('error', data))[:200]}")
        text = "".join(c.get("text", "") for o in data.get("output", []) if o.get("type") == "message" for c in o.get("content", []))
        return text, time.perf_counter() - t, data.get("usage", {})

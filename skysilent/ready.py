"""What has to be there before the bar can start, checked before anything slow is loaded, and said in plain words
with the next step. Nothing here reads lips: it only looks for files, asks for the key and copies a text."""
from __future__ import annotations

import os
import subprocess
import sys

from . import combine, versions
from .paths import DATA, MODELS, ROOT

# what ./setup.sh always fetches, and what each further kind of reader needs
ALWAYS = ("face_landmarker.task", "vsr/model.json", "vsr/model.pth", "vsr_big/pytorch_model.pt",
          "lm/model.json", "lm/model.pth", "lm/unigram5000.model")
KIND = {"flare": ("flare_large/model.pt", "FLARE", "./setup.sh"),
        "braven": ("braven_large/model.pt", "BRAVEn", "./setup.sh"),
        "usr": ("usr2_large/model.pt", "USR 2.0", "./setup.sh --usr")}


def models(names) -> None:
    """Stop with the next step when weights the chosen readers need are not downloaded yet."""
    if any(not (MODELS / f).exists() for f in ALWAYS):
        raise SystemExit("\nThe lip-reading models are not installed yet.\n"
                         "  Double-click Install.command, or run ./setup.sh in this folder (about 9 GB to download, once).\n"
                         "Then start this again.")
    for base in dict.fromkeys(versions.SPECS[n][0] for n in names):
        if base in KIND and not (MODELS / KIND[base][0]).exists():
            file, name, how = KIND[base]
            tip = ("\nBRAVEn comes from Google Drive, which refuses a file for some hours once it has been fetched too often. "
                   "Until it is there, Bar.command and Bar-Fast.command work without it." if base == "braven" else "")
            raise SystemExit(f"\nThe {name} model is not installed yet (models/{file}).\n"
                             f"  Run {how} in this folder, or double-click Install.command. What is already there is kept.{tip}")


def key() -> None:
    """Without an OpenAI key: ask for one here and keep it in .env (which git ignores), or stop and say how."""
    if combine.key(must=False):
        return
    print("\nThis way of starting puts GPT-6.3 Astra in between, and that needs your own OpenAI API key.\n"
          "(Bar.command and Bar-Direct.command need no key: Skydive works out the sentence itself.)\n"
          "The key is kept in the file .env in this folder, which git ignores, and is sent nowhere but to api.openai.com.", flush=True)
    if not sys.stdin.isatty():
        raise SystemExit("No OpenAI key. Copy .env.example to .env and put your key after OPENAI_API_KEY=")
    import getpass
    try:
        k = getpass.getpass("Paste your key and press Return (it is not shown), or press Return alone to stop: ").strip()
    except (EOFError, KeyboardInterrupt):
        k = ""
    if not k:
        raise SystemExit("\nNo key given. Start Bar.command instead, or come back with a key.")
    env = ROOT / ".env"
    kept = [l for l in env.read_text().splitlines() if not l.startswith("OPENAI_API_KEY=")] if env.exists() else []
    fd = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # readable by you alone
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(kept + ["OPENAI_API_KEY=" + k]) + "\n")
    os.chmod(env, 0o600)
    print("Saved to .env.\n", flush=True)


def skydive_told() -> None:
    """The first time a Direct mode starts: put the text Skydive has to be told into the clipboard and say where
    it goes. Skydive's settings cannot be read from here, so this asks once and takes your word for it."""
    mark = DATA / "skydive_told"
    if mark.exists():
        return
    try:
        subprocess.run(["pbcopy"], input=combine.DIRECT.encode(), check=True)
        copied = "It is in your clipboard now."
    except (OSError, subprocess.CalledProcessError):
        copied = "Copy it with: uv run skysilent instructions | pbcopy"
    print("\nOne thing to do once. In this mode the lip readers' guesses go to Skydive as they are, and Skydive has to be told\n"
          f"what such a line is. {copied}\n"
          "  1. Open Skydive's settings.\n"
          "  2. Under Custom instructions choose Edit, paste (Command+V), and save.\n"
          "Without it Skydive will not know what to make of the guesses.", flush=True)
    if sys.stdin.isatty():
        try:
            input("Press Return when that is done. ")
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nStopped.")
        DATA.mkdir(parents=True, exist_ok=True)
        mark.write_text("The text for Skydive's Custom instructions was copied and confirmed. Delete this file to be asked again.\n")
    print(flush=True)

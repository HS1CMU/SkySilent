#!/usr/bin/env bash
# Installs SkySilent from nothing: the Python packages (versions fixed by uv.lock) and the lip-reading weights.
# The weights are not part of this repository. They are downloaded here from where their authors (or a named
# re-upload) keep them: about 9 GB comes down, about 4 GB is kept in models/, and about 8 GB is on disk for a
# moment while FLARE is converted. Every download names a fixed revision and is checked against a known SHA-256,
# so two people who run this get the same bytes or an error.
# The weights are Auto-AVSR's, FLARE's and BRAVEn's: the three kinds of lip reader the bar combines. They are for
# NON-COMMERCIAL use only: Auto-AVSR's and BRAVEn's were trained on research-only datasets such as LRS3, and
# FLARE's are CC BY-NC 4.0. See THIRD_PARTY_NOTICES.md.
#   ./setup.sh --no-flare    skips FLARE (4.8 GB less to download)
#   ./setup.sh --no-braven   skips BRAVEn (2 GB less to download); `--readers three` needs it, `--fast` does not
#   ./setup.sh --usr         also fetches USR 2.0, a fourth kind that has not helped (4 GB passes through, 1 GB is kept)
set -euo pipefail
cd "$(dirname "$0")"
FLARE=1
BRAVEN=1
USR=0
for arg in "$@"; do
  case "$arg" in
    --no-flare) FLARE=0 ;;
    --no-braven) BRAVEN=0 ;;
    --usr) USR=1 ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
uv sync

get() {  # sha256 path url
  if [ -f "$2" ] && echo "$1  $2" | shasum -a 256 -c - >/dev/null 2>&1; then echo "ok  $2"; return; fi
  mkdir -p "$(dirname "$2")"
  echo "get $2"
  curl -fL --retry 4 --progress-bar -o "$2.part" "$3"
  echo "$1  $2.part" | shasum -a 256 -c - >/dev/null || { echo "Checksum mismatch: $2 (the server sent something else than the pinned file)"; exit 1; }
  mv "$2.part" "$2"
}

HF=https://huggingface.co
get e062e8c58579f54cb51087e639e674781189809905db4162efe0fe1325356d4f models/vsr/model.json "$HF/Amanvir/LRS3_V_WER19.1/resolve/c0b413f56b164565865a63f00774ee55a9738cc5/model.json"
get e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3 models/vsr/model.pth "$HF/Amanvir/LRS3_V_WER19.1/resolve/c0b413f56b164565865a63f00774ee55a9738cc5/model.pth"
get 6e2d2004e4066af3e5a3d74c53b0d648fd53904da07178671d1cbe28a206d548 models/lm/model.json "$HF/Amanvir/lm_en_subword/resolve/f4e39b6d0904b2a900c53a2fff0377796c797bdc/model.json"
get c75aa39020dec98f432c8689b145d3f4cc407d4daa90a0c64202386c34f83c18 models/lm/model.pth "$HF/Amanvir/lm_en_subword/resolve/f4e39b6d0904b2a900c53a2fff0377796c797bdc/model.pth"
get 2c1d648ccf5fdce6612ecbea2ffbd1cab5aabc90458781186175c3911c4bdb1e models/lm/unigram5000.model "https://github.com/mpc001/auto_avsr/raw/182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model"
get fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb models/vsr_big/pytorch_model.pt "$HF/aaahmet/silent-lip-reader-model/resolve/ff1e35515594eb4562c469b99d147cf6a3d2891e/pytorch_model.pt"
get 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff models/face_landmarker.task "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


# FLARE (Zhang et al., NeurIPS 2026): a 4.8 GB training checkpoint, of which only the weights are kept (0.8 GB).
# The checkpoint is a pickle from someone else's training run; skysilent/flare/convert.py reads tensors from it and
# refuses everything else.
if [ "$FLARE" = 1 ] && [ ! -f models/flare_large/model.pt ]; then
  FLARE_REV=6187ad650dc1786a8efc8b6bfbee37bbf62c4b2e
  get ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25 models/flare_large/checkpoint_last.pt \
    "$HF/Anony94/FLARE-checkpoints/resolve/$FLARE_REV/exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt"
  uv run python -m skysilent.flare.convert models/flare_large/checkpoint_last.pt models/flare_large/model.pt
  rm -f models/flare_large/checkpoint_last.pt
fi

# BRAVEn Large (Haliassos et al., ICASSP 2024): the authors keep it on Google Drive, 2 GB, of which half is kept
# (the same weights in half precision). The file is a plain dictionary of tensors and is opened as such.
# Google limits how often a file may be fetched in a day. When the limit is used up it sends a web page in place
# of the file, the checksum fails and nothing is kept: try again some hours later.
if [ "$BRAVEN" = 1 ] && [ ! -f models/braven_large/model.pt ]; then
  if ! ( get 8dd3bbf4e8d6287e87e7c3d9bc65f6238b4d75b12040e10f5589e3c6e76bda8f models/braven_large/source.pth \
    "https://drive.usercontent.google.com/download?id=1bU-bFxEiXNXNoOLKaAz6_9j7XuE7f_6r&export=download&confirm=t" ); then
    rm -f models/braven_large/source.pth.part
    echo
    echo "BRAVEn was not fetched: Google Drive refuses a file for some hours once it has been downloaded too often."
    echo "Everything else is installed. Run ./setup.sh again later. Until then Bar.command and Bar-Fast.command work:"
    echo "they read with Auto-AVSR and FLARE and do not need BRAVEn."
    exit 1
  fi
  uv run python -m skysilent.raven.convert models/braven_large/source.pth models/braven_large/model.pt large
  rm -f models/braven_large/source.pth
fi

# USR 2.0 Large, high-resource (Haliassos et al., 2026): on the same authors' Google Drive, 4 GB, with the same daily
# limit. One network for lips, sound and both, saved twice over; the lip-reading part is kept, in half precision.
if [ "$USR" = 1 ] && [ ! -f models/usr2_large/model.pt ]; then
  get 539e955f67d3f2509c3b05f0fbe11cd4c1bf659e55801504d47ad1fec702bb04 models/usr2_large/source.pth \
    "https://drive.usercontent.google.com/download?id=1XDNLfZMv_nn8ALiFmDh3asrJKGC2uHs1&export=download&confirm=t"
  uv run python -m skysilent.raven.convert models/usr2_large/source.pth models/usr2_large/model.pt large usr2
  rm -f models/usr2_large/source.pth
fi

echo
echo "Installed. Next: double-click Calibrate.command (or: uv run skysilent calibrate)."

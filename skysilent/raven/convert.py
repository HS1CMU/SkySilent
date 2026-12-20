"""A released RAVEn, BRAVEn or USR 2.0 checkpoint -> a smaller file that holds only the weights the lip reader uses.

The checkpoint is a plain dictionary of tensors, so PyTorch's weights-only reader opens it and nothing in it can run.

python -m skysilent.raven.convert vsr_..._braven.pth models/braven_large/model.pt large
python -m skysilent.raven.convert usr2_large.pth models/usr2_large/model.pt large usr2
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

# USR 2.0 keeps the network that is used under this name, next to a second copy that only its training needed.
USR_KEPT = "_orig_mod.model.backbone."
# The same network reads lips, sound, and both. The lip-reading parts, and what the network here calls them:
USR_LIPS = {"encoder.frontend_v.": "encoder.frontend.", "encoder.linear_v.": "encoder.embed.0.",
            "decoder.out_layer_v.": "decoder.output_layer.", "ctc_v.": "ctc."}
USR_SOUND = ("encoder.frontend_a.", "encoder.linear_a.", "encoder.linear_av.", "decoder.out_layer_a.",
             "decoder.out_layer_av.", "ctc_a.", "ctc_av.")


def usr_lips(state: dict) -> dict:
    """The lip-reading part of a USR 2.0 checkpoint, under this network's names."""
    out = {}
    for name, value in state.items():
        if not name.startswith(USR_KEPT):
            continue
        name = name[len(USR_KEPT):]
        if name.startswith(USR_SOUND):
            continue
        for theirs, ours in USR_LIPS.items():
            if name.startswith(theirs):
                name = ours + name[len(theirs):]
        out[name] = value
    return out


def convert(src: str, dst: str, size: str = "large", kind: str = "raven") -> int:
    from . import HERE, KINDS, Model
    if kind not in KINDS:
        raise SystemExit(f"Kind is one of: {', '.join(KINDS)}")
    state = torch.load(src, map_location="cpu", weights_only=True)
    if kind == "usr2":
        state = usr_lips(state)
    weights = {k: v.half() if v.is_floating_point() else v for k, v in state.items() if torch.is_tensor(v)}
    odim = len((HERE / "unigram1000_units.txt").read_text(encoding="utf-8").splitlines()) + 2
    Model(odim, size, kind).load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in weights.items()})  # raises if they do not fit
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": f"{kind}-{size}-v1", "weights": weights}, dst)
    return sum(v.numel() for v in weights.values())


if __name__ == "__main__":
    n = convert(*sys.argv[1:5])
    print(f"kept {n / 1e6:.0f}M parameters -> {sys.argv[2]}")

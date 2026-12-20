"""Reading with Auto-AVSR through Lipflow, on this Mac: the larger public checkpoint, and a free reading that
returns the best guesses."""
from __future__ import annotations

import torch

from . import paths
from .metrics import norm
from lipflow.vsr import LipReader


def load_big(beam_size: int = 10, use_lm: bool = True) -> LipReader:
    """The other public Auto-AVSR checkpoint (3291 h of training video, 20.3% WER on LRS3). Same network as
    the LRS3 one, with older parameter names, so it runs in the same code."""
    reader = LipReader(beam_size=beam_size, use_lm=use_lm, personal=False)
    reader.model.load_state_dict(rename_big(torch.load(paths.MODELS / "vsr_big" / "pytorch_model.pt",
                                                       map_location="cpu", weights_only=True)))
    reader.model.eval()
    return reader


def rename_big(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        if k.startswith("frontend."):
            k = "encoder." + k
        elif k.startswith("proj_encoder."):
            k = "encoder.embed.0." + k.removeprefix("proj_encoder.")
        out[k] = v
    return out


def open_(reader: LipReader, enc: torch.Tensor, nbest: int = 5) -> list[str]:
    hyps = reader.beam_search(enc, nbest=nbest)
    return [norm(h) for h in ([hyps] if isinstance(hyps, str) else hyps)]


def sync(enc):
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    return enc

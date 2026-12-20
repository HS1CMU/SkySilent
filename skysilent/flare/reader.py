"""FLARE as one more reader: mouth crops and, when there are any, face crops in; the n best sentences out."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..paths import MODELS
from .model import BOS, EOS, PAD, UNK, FlareModel, beam_search

HERE = Path(__file__).resolve().parent
WEIGHTS = MODELS / "flare_large" / "model.pt"
MEAN, STD = 0.421, 0.165  # FLARE's own normalisation


class Tokenizer:
    def __init__(self):
        import sentencepiece
        self.spm = sentencepiece.SentencePieceProcessor(model_file=str(HERE / "spm_unigram1000.model"))
        words = [l.split()[0] for l in (HERE / "dict.wrd.txt").read_text(encoding="utf8").splitlines() if l.strip()]
        self.symbols = ["<s>", "<pad>", "</s>", "<unk>"] + words
        self.index = {s: i for i, s in enumerate(self.symbols)}

    def encode(self, text: str) -> list[int]:
        return [self.index.get(p, UNK) for p in self.spm.encode(text.lower(), out_type=str)]

    def decode(self, ids) -> str:
        return "".join(self.symbols[i] for i in ids if i not in (BOS, PAD, EOS)).replace("\u2581", " ").strip().lower()


def to_tensor(clip: np.ndarray | None) -> torch.Tensor | None:
    """uint8 (T, 96, 96) -> float (1, 1, T, 88, 88)"""
    if clip is None:
        return None
    x = torch.from_numpy(np.ascontiguousarray(clip[:, 4:92, 4:92])).float() / 255.0
    return ((x - MEAN) / STD)[None, None]


class FlareReader:
    def __init__(self, beam_size: int = 10, weights: Path = WEIGHTS):
        if not Path(weights).exists():
            raise SystemExit("The FLARE weights are not here. Run ./setup.sh (it downloads 4.8 GB once and keeps 0.8 GB).")
        self.beam_size = beam_size
        self.tok = Tokenizer()
        self.model = FlareModel()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict({k: v.float() for k, v in state["weights"].items()})
        self.model.eval()
        self.enc_device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model.encoder.to(self.enc_device)  # the search stays on the CPU, like the other readers'

    @torch.inference_mode()
    def encode(self, rois: np.ndarray, faces: np.ndarray | None = None) -> torch.Tensor:
        if faces is not None and len(faces) != len(rois):
            faces = None  # a face track of another length cannot be lined up with the mouth: read the mouth alone
        lip, face = to_tensor(rois), to_tensor(faces)
        return self.model.encoder(face.to(self.enc_device) if face is not None else None, lip.to(self.enc_device)).cpu()

    @torch.inference_mode()
    def search(self, enc: torch.Tensor, nbest: int = 5) -> list[str]:
        out = []
        for h in beam_search(self.model.decoder, enc, beam=self.beam_size):
            text = self.tok.decode(h.tokens)
            if text and text not in out:
                out.append(text)
        return out[:nbest]

    def read(self, rois: np.ndarray, faces: np.ndarray | None = None, nbest: int = 5) -> list[str]:
        return self.search(self.encode(rois, faces), nbest) if len(rois) >= 5 else []

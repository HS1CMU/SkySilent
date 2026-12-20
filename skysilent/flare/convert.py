"""The released FLARE checkpoint -> a small file that holds only its weights.

The checkpoint is a Python pickle from someone else's training run. A pickle can run code when it is opened, so this
reader builds tensors and plain containers and nothing else: every other name in the file becomes an inert stand-in.

python -m skysilent.flare.convert checkpoint_last.pt models/flare_large/model.pt
"""
from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import torch

# Exactly the names a tensor checkpoint needs. Anything else, including eval, exec, getattr and os, is not looked up.
ALLOWED = {
    ("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"), ("torch", "HalfStorage"), ("torch", "DoubleStorage"), ("torch", "LongStorage"),
    ("torch", "IntStorage"), ("torch", "ShortStorage"), ("torch", "CharStorage"), ("torch", "ByteStorage"),
    ("torch", "BoolStorage"), ("torch", "BFloat16Storage"), ("torch", "Size"), ("torch", "device"),
    ("torch.serialization", "_get_layout"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"),
    ("builtins", "int"), ("builtins", "float"), ("builtins", "bool"), ("builtins", "str"), ("builtins", "bytes"),
    ("builtins", "complex"), ("builtins", "slice"), ("builtins", "bytearray"),
}


class _Inert:
    """Stands in for the fairseq and omegaconf objects in the checkpoint. It keeps nothing and does nothing."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Inert()

    def __setitem__(self, key, value):
        pass

    def append(self, value):
        pass

    def extend(self, values):
        pass

    def update(self, *args, **kwargs):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        return _Inert


_strict = types.ModuleType("skysilent_strict_pickle")
_strict.Unpickler = _Unpickler
_strict.load = lambda f, **k: _Unpickler(f, **k).load()
_strict.__name__ = "skysilent_strict_pickle"

PREFIXES = {
    "encoder.w2v_model.feature_extractor_video_face.": "encoder.face.",
    "encoder.w2v_model.feature_extractor_video_lip.": "encoder.lip.",
    "encoder.w2v_model.layer_norm.": "encoder.layer_norm.",
    "encoder.w2v_model.post_extract_proj.": "encoder.post_extract_proj.",
    "encoder.w2v_model.encoder.layers.": "encoder.layers.",
    "decoder.embed_tokens.": "decoder.embed_tokens.",
    "decoder.layers.": "decoder.layers.",
    "decoder.layer_norm.": "decoder.layer_norm.",
}


def convert(src: str, dst: str, dtype=torch.float16) -> int:
    state = torch.load(src, map_location="cpu", pickle_module=_strict, weights_only=False)
    weights = {}
    for key, value in state["model"].items():
        for old, new in PREFIXES.items():
            if key.startswith(old) and torch.is_tensor(value):
                weights[new + key[len(old):]] = value.to(dtype) if value.is_floating_point() else value
    from .model import FlareModel
    missing, unexpected = FlareModel().load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise SystemExit(f"The weights do not fit the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "flare-large-v1", "weights": weights}, dst)
    return sum(v.numel() for v in weights.values())


if __name__ == "__main__":
    n = convert(sys.argv[1], sys.argv[2])
    print(f"kept {n / 1e6:.0f}M parameters -> {sys.argv[2]}")

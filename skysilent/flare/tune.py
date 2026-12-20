"""FLARE tuned to one speaker: rank-8 adapters on every linear layer of its encoder blocks, the recipe that
calibrate.lora uses on Auto-AVSR (after batanus/lip-dictation, MIT). Everything else stays frozen.

Training the front ends, norms and biases instead (silent-dictation's 'light' recipe) gained nothing on the same
40 clips; this did: 46% -> 58% of the words of unseen silent sentences in the first guess."""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F

from .model import EOS, PAD
from .reader import MEAN, STD

RANK, SCALE = 8, 2.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _stream(x: np.ndarray, oy: int, ox: int, flip: bool, gain: float, bias: float, gaps) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(x[:, oy:oy + 88, ox:ox + 88])).float() / 255.0
    t = (t - MEAN) / STD
    if flip:
        t = t.flip(-1)
    t = t * gain + bias
    for start, n in gaps:  # short stretches blanked out, so that no single frame is leaned on
        t[start:start + n] = t.mean()
    return t[None, None]


def _augment(clip: dict, rng) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The mouth and the face get the same shift, mirror, brightness and gaps: they show the same moment."""
    n = len(clip["rois"])
    oy, ox = (int(v) for v in rng.integers(0, 9, size=2))
    how = (oy, ox, bool(rng.random() < 0.5), float(rng.uniform(0.85, 1.15)), float(rng.uniform(-0.3, 0.3)),
           [(int(rng.integers(0, max(1, n - 10))), int(rng.integers(0, 11))) for _ in range(2)])
    faces = clip.get("faces")
    return _stream(clip["rois"], *how), (_stream(faces, *how) if faces is not None and len(faces) == n else None)


def lora(reader, clips: list[dict], epochs: int = 8, lr: float = 3e-4, seed: int = 0, log=print) -> dict:
    """Returns the adapters {layer name: (a, b)}; apply_lora() puts them on a fresh copy of the same weights."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    m, dev = reader.model, reader.enc_device
    m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    layers, hooks, names = [], [], []
    for name, layer in m.encoder.layers.named_modules():
        if isinstance(layer, torch.nn.Linear) and name.split(".")[-1] in TARGETS:
            a = torch.nn.Parameter(torch.randn(RANK, layer.in_features, device=dev) / layer.in_features ** 0.5)
            b = torch.nn.Parameter(torch.zeros(layer.out_features, RANK, device=dev))
            layers.append((layer, a, b))
            names.append(name)
            hooks.append(layer.register_forward_hook(lambda _, x, y, a=a, b=b: y + SCALE * (x[0] @ a.T @ b.T)))
    params = [p for _, a, b in layers for p in (a, b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    clean = lambda text: " ".join(re.sub(r"[^a-z' ]+", " ", text.lower()).split())
    data = [(c, reader.tok.encode(clean(c["text"]))) for c in clips]
    eos = torch.tensor([EOS], device=dev)
    for ep in range(epochs):
        total = 0.0
        for i in rng.permutation(len(data)):
            clip, ys = data[i]
            lip, face = _augment(clip, rng)
            enc = m.encoder(face.to(dev) if face is not None else None, lip.to(dev))
            y = torch.as_tensor(ys, device=dev)
            logits = m.decoder(torch.cat([eos, y])[None], enc, None)
            loss = F.cross_entropy(logits.float().transpose(1, 2), torch.cat([y, eos])[None], ignore_index=PAD, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            total += float(loss.detach())
        log(f"  lora epoch {ep + 1}/{epochs}: loss {total / len(data):.3f}")
    for h in hooks:
        h.remove()
    with torch.no_grad():
        for layer, a, b in layers:  # merged into the weights: free at reading time
            layer.weight += SCALE * (b @ a)
    m.decoder.to("cpu")
    return {n: (a.detach().cpu(), b.detach().cpu()) for n, (_, a, b) in zip(names, layers)}


def apply_lora(reader, adapters: dict):
    mods = dict(reader.model.encoder.layers.named_modules())
    with torch.no_grad():
        for name, (a, b) in adapters.items():
            w = mods[name].weight
            w += SCALE * (b.to(w.device, w.dtype) @ a.to(w.device, w.dtype))

"""Adapt the visual model to one face from a few minutes of labelled clips. Two published recipes.

frontend  Lipflow's: train the 3D-conv + ResNet front end and the first encoder layer.
lora      lip-dictation's: freeze everything, add rank-8 adapters to every encoder layer.
          Adapted from batanus/lip-dictation, sidecar/lipread/personal.py (MIT, see THIRD_PARTY_NOTICES.md).
"""
import random

import torch

from lipflow.train_vsr import _augment, _targets, clip_loss, finetune

RANK, SCALE, TARGETS = 8, 2.0, ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")


def frontend(reader, clips, epochs: int = 6):
    finetune(clips, epochs=epochs, reader=reader)


def lora(reader, clips, epochs: int = 8, lr: float = 3e-4, seed: int = 0) -> dict:
    """Returns the adapters {layer name: (a, b)}; apply_lora() puts them on a fresh copy of the same weights."""
    random.seed(seed)
    torch.manual_seed(seed)
    m, dev = reader.model, reader.enc_device
    m.to(dev)
    for p in m.parameters():
        p.requires_grad_(False)
    layers, hooks, names = [], [], []
    for name, layer in m.encoder.encoders.named_modules():
        if isinstance(layer, torch.nn.Linear) and name.split(".")[-1] in TARGETS:
            a = torch.nn.Parameter(torch.randn(RANK, layer.in_features, device=dev) / layer.in_features ** 0.5)
            b = torch.nn.Parameter(torch.zeros(layer.out_features, RANK, device=dev))
            layers.append((layer, a, b))
            names.append(name)
            hooks.append(layer.register_forward_hook(lambda _, x, y, a=a, b=b: y + SCALE * (x[0] @ a.T @ b.T)))
    params = [p for _, a, b in layers for p in (a, b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    data = [(c["rois"], _targets(reader, c["text"])) for c in clips]
    for ep in range(epochs):
        m.train()
        for mod in m.modules():  # a few clips would wreck the batch norm statistics
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()
        random.shuffle(data)
        total = 0.0
        for rois, ys in data:
            loss = clip_loss(reader, _augment(rois), ys)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            total += float(loss.detach())
        print(f"  lora epoch {ep + 1}/{epochs}: loss {total / len(data):.3f}", flush=True)
    for h in hooks:
        h.remove()
    with torch.no_grad():
        for layer, a, b in layers:  # merged into the weights: free at reading time
            layer.weight += SCALE * (b @ a)
    m.eval()
    m.decoder.to(reader.device)
    m.ctc.to(reader.device)
    return {n: (a.detach().cpu(), b.detach().cpu()) for n, (_, a, b) in zip(names, layers)}


def apply_lora(reader, adapters: dict):
    mods = dict(reader.model.encoder.encoders.named_modules())
    with torch.no_grad():
        for name, (a, b) in adapters.items():
            w = mods[name].weight
            w += SCALE * (b.to(w.device, w.dtype) @ a.to(w.device, w.dtype))


RECIPES = {"frontend": frontend, "lora": lora}

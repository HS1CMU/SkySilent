"""FLARE lip reader: looks at the mouth and at the whole face together.

"Learning Visual Speech Representations via Cross-Modal Distillation and Joint Face-Lip Modeling", Jing-Xuan Zhang
et al., NeurIPS 2026 (arXiv:2610.19559), https://github.com/jxzhanggg/FLARE, MIT (LICENSE-FLARE).

model.py, convnext.py, spm_unigram1000.model and dict.wrd.txt are copied unchanged from Silent Dictation's plain
PyTorch port, which runs without fairseq: https://github.com/KeWang0622/silent-dictation at 23e2661, Apache-2.0,
Copyright 2026 Ke Wang and Silent Dictation contributors (LICENSE-SILENT-DICTATION). convnext.py is FLARE's own file,
itself based on ConvNeXt by Meta Platforms (MIT). convert.py and reader.py are SkySilent's.

The weights are CC BY-NC 4.0: non-commercial use only. setup.sh downloads them; they are never part of this repo.
"""

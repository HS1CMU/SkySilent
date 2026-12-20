# Third-party notices

SkySilent's own code is MIT ([LICENSE](LICENSE)). It stands on the models and code below.

**The model weights are for non-commercial use only.** No weights are in this repository. `./setup.sh` downloads them
to `models/` on your Mac from the sources named here, each at a fixed revision and checked against a SHA-256. The MIT
license of SkySilent's code does not extend to them, and neither does the license of the code that loads them. If you
want to use SkySilent commercially, you need weights you have the right to use that way.

## Model weights (downloaded by `setup.sh`, not redistributed)

| Weights | Used for | Source `setup.sh` fetches | Terms |
| --- | --- | --- | --- |
| Auto-AVSR visual model, LRS3 (`models/vsr`) | the network's configuration, and the reader named `small` | `huggingface.co/Amanvir/LRS3_V_WER19.1` (Chaplin's mirror of the Auto-AVSR release) | Auto-AVSR's authors: the models "may have their own licenses or terms and conditions derived from the dataset used for training". Trained on LRS3, a research-only dataset. **Non-commercial research use only.** |
| Auto-AVSR visual model, 3291 h (`models/vsr_big`) | the Auto-AVSR reader of every default set (`big`, `tuned A`) | `huggingface.co/aaahmet/silent-lip-reader-model`, a re-upload that is byte for byte the upstream `vsr_trlrs2lrs3vox2avsp_base.pth` | As above; trained on LRS2, LRS3, VoxCeleb2 and AVSpeech. A "MIT" label on a re-upload does not change the upstream terms. **Non-commercial research use only.** |
| Auto-AVSR subword language model (`models/lm`) | beam search of the Auto-AVSR readers | `huggingface.co/Amanvir/lm_en_subword`; its SentencePiece model from `github.com/mpc001/auto_avsr` | As above. **Non-commercial research use only.** |
| FLARE Large (`models/flare_large`) | the FLARE reader (`flare`, `flare tuned`) | `huggingface.co/Anony94/FLARE-checkpoints`. Only the weights are kept; see `skysilent/flare/convert.py` | **CC BY-NC 4.0.** Zhang et al., NeurIPS 2026, arXiv:2610.19559 |
| BRAVEn Large (`models/braven_large`) | the BRAVEn reader (`braven`, `braven tuned`) | the authors' Google Drive, linked from `github.com/ahaliassos/raven`. Kept in half precision | The code is MIT; the weights were trained on LRS3 and VoxCeleb2, research-only datasets. **Treat as non-commercial research use only.** Haliassos et al., ICASSP 2024 |
| USR 2.0 Large, high-resource (`models/usr2_large`), optional: `./setup.sh --usr` | a fourth reader (`usr`, `usr tuned`), not part of any default | the authors' Google Drive, linked from `github.com/ahaliassos/usr2`. Only the lip-reading part is kept, in half precision | The code is MIT; trained on LRS3 and VoxCeleb2. **Treat as non-commercial research use only.** Haliassos, Mira and Petridis, arXiv:2602.19316 |
| MediaPipe Face Landmarker (`models/face_landmarker.task`) | finding the face and the mouth in each frame | `storage.googleapis.com/mediapipe-models` | Google; Apache-2.0 according to its model card |

Auto-AVSR: Ma, Haliassos, Fernandez-Lopez, Chen, Petridis and Pantic, ICASSP 2023, https://github.com/mpc001/auto_avsr.

The readers tuned to your face are made on your Mac from these weights and your own recordings (`data/tuned/`). They
are derived from the weights above and fall under the same terms.

## Code used as a pinned dependency, not copied here

- **Lipflow**, Copyright (c) 2026 Amy Zhou, MIT. https://github.com/amywork777/lipflow, pinned to commit `748ff05`.
  Mouth crops, the Auto-AVSR model wrapper, beam search and front-end fine-tuning. It bundles a trimmed copy of
  ESPnet (Apache-2.0, Copyright 2017 Johns Hopkins University and ESPnet contributors) and preprocessing adapted
  from Auto-AVSR (Apache-2.0, Pingchuan Ma et al., Imperial College London), and credits Chaplin (MIT, Amanvir
  Parhar). Lipflow declares further packages of its own (among them `anthropic`, `mlx-lm`, `sounddevice`, `pynput`,
  `requests`); `uv` installs them, and SkySilent never calls them. (MediaPipe loads the `sounddevice` library when it is
  imported; no audio stream is ever opened.)
- Python packages installed from PyPI at the versions in `uv.lock`, each under its own license: PyTorch
  (BSD-3-Clause and others), NumPy (BSD-3-Clause), OpenCV (Apache-2.0), PyAV (BSD-3-Clause; its wheels bundle FFmpeg
  and codec libraries under their own terms), SentencePiece (Apache-2.0), MediaPipe (Apache-2.0), PyObjC (MIT).

## Code adapted

- `skysilent/calibrate.py`, `lora()`: from lip-dictation, `sidecar/lipread/personal.py`, Copyright (c) 2026
  lip-dictation contributors, MIT. https://github.com/batanus/lip-dictation

  > Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
  > documentation files (the "Software"), to deal in the Software without restriction, including without limitation
  > the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
  > to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
  > copyright notice and this permission notice shall be included in all copies or substantial portions of the
  > Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
  > LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
  > SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
  > OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
  > DEALINGS IN THE SOFTWARE.

- `skysilent/flare/tune.py`: the same recipe applied to FLARE's layers.
- `skysilent/takes.py`, `face_crops()`: after Silent Dictation's `silentdict/roi.py` `face_crops` (Apache-2.0, below),
  adapted to this repository's face tracker.

## Files copied in, unchanged

- `skysilent/flare/model.py`, `convnext.py`, `spm_unigram1000.model`, `dict.wrd.txt`: the FLARE lip reader in plain
  PyTorch.
  FLARE: Copyright (c) 2026 Jing-Xuan Zhang, MIT ([skysilent/flare/LICENSE-FLARE](skysilent/flare/LICENSE-FLARE)),
  https://github.com/jxzhanggg/FLARE.
  The port that runs without fairseq: Silent Dictation, Copyright 2026 Ke Wang and Silent Dictation contributors,
  Apache-2.0 ([skysilent/flare/LICENSE-SILENT-DICTATION](skysilent/flare/LICENSE-SILENT-DICTATION)),
  https://github.com/KeWang0622/silent-dictation at `23e2661`.
  `convnext.py` is FLARE's, itself based on ConvNeXt by Meta Platforms (MIT).
- `skysilent/raven/unigram1000_units.txt`: the list of 1000 sentence pieces that RAVEn and BRAVEn write with, from
  https://github.com/ahaliassos/raven at `9fd9a37`. Copyright (c) 2023 ahaliassos, MIT
  ([skysilent/raven/LICENSE-RAVEN](skysilent/raven/LICENSE-RAVEN)). USR 2.0 writes with the same list.

## Written here after reading the original

- `skysilent/raven/__init__.py`: the RAVEn/BRAVEn encoder layer (a learned scale on each branch, batch norm before
  the feed-forward) and its linear input layer, written on Lipflow's copy of ESPnet after reading the code of
  https://github.com/ahaliassos/raven (MIT, as above). No file of that repository is included or run.
  The USR 2.0 variant of that layer (layer norm in place of batch norm), and in `skysilent/raven/convert.py` the
  names of the lip-reading parts of its checkpoint, after reading https://github.com/ahaliassos/usr2 at `e9e9c94`,
  Copyright (c) 2026 Alexandros Haliassos, MIT. No file of that repository is included or run either.

## Text

- `script/calibration.txt` and `script/more.txt` include Harvard sentences (IEEE Recommended Practice for Speech
  Quality Measurements, 1969).

## Services and names

SkySilent sends text to OpenAI's API (GPT-6.3 Astra) with your own key when you choose a mode that does, and types
into OpenAI Skydive on your Mac. Neither is open source or part of this repository. SkySilent is an independent
project: it is not affiliated with, endorsed by or sponsored by OpenAI. Skydive, GPT and the OpenAI logo belong to
OpenAI. No logo of any model comes with this repository ([skysilent/logos/README.md](skysilent/logos/README.md)).

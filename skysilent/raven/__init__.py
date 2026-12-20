"""RAVEn, BRAVEn and USR 2.0 as lip readers (Haliassos et al.: ICLR 2023, ICASSP 2024 and arXiv 2602.19316;
github.com/ahaliassos/raven and github.com/ahaliassos/usr2, both MIT).

Another kind of model than Auto-AVSR: pretrained without labels (video and audio teaching each other), then
fine-tuned to read lips. A plain Transformer, no convolution inside the layers, 1000 sentence pieces instead of 5000.
The same 96x96 mouth crops go in. USR 2.0 is one network for lips, sound and both, trained further on its own
guesses for unlabelled video; only its lip-reading part is used here.

Nothing of their repositories runs here. Their network differs from the Auto-AVSR one that Lipflow ships in two
places only, and both are written out below after reading their code: the layers scale each branch by a learned
vector and normalise before the feed-forward (RAVEn and BRAVEn by batch statistics, USR 2.0 by layer), and the input
is a bare linear layer. Everything else (front end, attention, decoder, CTC, beam search) is Lipflow's copy of
ESPnet, so weights go in by name.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.pytorch_backend.backbones.conv3d_extractor import Conv3dResNet
from espnet.nets.pytorch_backend.ctc import CTC
from espnet.nets.pytorch_backend.transformer.attention import RelPositionMultiHeadedAttention
from espnet.nets.pytorch_backend.transformer.decoder import Decoder
from espnet.nets.pytorch_backend.transformer.embedding import RelPositionalEncoding
from espnet.nets.pytorch_backend.transformer.label_smoothing_loss import LabelSmoothingLoss
from espnet.nets.pytorch_backend.transformer.layer_norm import LayerNorm
from espnet.nets.pytorch_backend.transformer.positionwise_feed_forward import PositionwiseFeedForward
from espnet.nets.pytorch_backend.transformer.repeat import repeat
from espnet.nets.scorers.ctc import CTCPrefixScorer
from espnet.nets.scorers.length_bonus import LengthBonus
from lipflow.vsr import LipReader, _skip_init, pick_encoder_device

HERE = Path(__file__).parent
# width, heads, feed-forward width, encoder layers, decoder layers
SIZES = {"large": (1024, 16, 4096, 24, 9), "base+": (768, 12, 3072, 12, 6), "base": (512, 8, 2048, 12, 6)}
KINDS = ("raven", "usr2")  # what a converted file says it holds; "raven" is RAVEn or BRAVEn
DROPOUT = 0.1


class Layer(nn.Module):
    def __init__(self, dim: int, heads: int, units: int, kind: str = "raven"):
        super().__init__()
        self.self_attn = RelPositionMultiHeadedAttention(heads, dim, DROPOUT)
        self.feed_forward = PositionwiseFeedForward(dim, units, DROPOUT)
        self.over_time = kind == "raven"  # batch statistics run over time; USR 2.0 normalises each frame by itself
        self.norm_mha, self.norm_ff = LayerNorm(dim), nn.BatchNorm1d(dim) if self.over_time else LayerNorm(dim)
        self.gamma_mha, self.gamma_ff = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.ones(dim))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x_pos, mask):
        x, pos = x_pos
        y = self.norm_mha(x)
        x = x + self.dropout(self.gamma_mha * self.self_attn(y, y, y, pos, mask))
        y = self.norm_ff(x.transpose(1, 2)).transpose(1, 2) if self.over_time else self.norm_ff(x)
        x = x + self.dropout(self.gamma_ff * self.feed_forward(y))
        return (x, pos), mask


class Encoder(nn.Module):
    normalize_before = True  # what LipReader.backend asks before it applies after_norm

    def __init__(self, dim: int, heads: int, units: int, layers: int, kind: str = "raven"):
        super().__init__()
        self.frontend = Conv3dResNet(relu_type="swish")
        self.embed = nn.Sequential(nn.Linear(512, dim), RelPositionalEncoding(dim, DROPOUT))
        self.encoders = repeat(layers, lambda: Layer(dim, heads, units, kind))
        self.after_norm = LayerNorm(dim)

    def forward(self, xs, masks):  # (B, 1, T, 88, 88) -> (B, T, dim); what the tuning loss calls
        (xs, _), masks = self.encoders(self.embed(self.frontend(xs)), masks)
        return self.after_norm(xs), masks


class Model(nn.Module):
    def __init__(self, odim: int, size: str, kind: str = "raven"):
        super().__init__()
        dim, heads, units, layers, dlayers = SIZES[size]
        self.encoder = Encoder(dim, heads, units, layers, kind)
        self.decoder = Decoder(odim, attention_dim=dim, attention_heads=heads, linear_units=units, num_blocks=dlayers,
                               dropout_rate=DROPOUT, positional_dropout_rate=DROPOUT,
                               self_attention_dropout_rate=DROPOUT, src_attention_dropout_rate=DROPOUT)
        self.ctc = CTC(odim, dim, DROPOUT, ctc_type="builtin", reduce=True)
        self.sos = self.eos = odim - 1
        self.criterion = LabelSmoothingLoss(odim, -1, 0.1, False)

    def scorers(self):
        return dict(decoder=self.decoder, ctc=CTCPrefixScorer(self.ctc, self.eos))


class Tok:
    """Text -> piece ids, for tuning. The authors released the list of 1000 pieces but not the tokenizer that goes
    with it, so a word is split into the listed pieces with the best total score, borrowing the scores of FLARE's
    tokenizer for the pieces the two share. On 721 words this model wrote itself, 96% come out as it split them."""

    def __init__(self, token_list: list[str]):
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(HERE.parent / "flare" / "spm_unigram1000.model"))
        self.score = {sp.id_to_piece(i).upper(): sp.get_score(i) for i in range(sp.get_piece_size())}
        self.low = min(self.score.values()) - 2.0
        self.id = {t: i for i, t in enumerate(token_list)}

    def pieces(self, word: str) -> list[str]:
        n = len(word)
        best: list = [None] * n + [(0.0, [])]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n + 1):
                if word[i:j] in self.id and best[j] is not None:
                    total = self.score.get(word[i:j], self.low) + best[j][0]
                    if best[i] is None or total > best[i][0]:
                        best[i] = (total, [word[i:j]] + best[j][1])
        return best[0][1] if best[0] else ["<unk>"]

    def __call__(self, text: str) -> list[int]:
        return [self.id[p] for w in text.upper().split() for p in self.pieces("\u2581" + w)]


class RavenReader(LipReader):
    """Reads like Lipflow's LipReader (frontend, backend, encode, beam_search), with this network inside."""

    def __init__(self, weights: str | Path, beam_size: int = 10, ctc_weight: float = 0.1):
        self.enc_device, self.device = pick_encoder_device("auto"), torch.device("cpu")
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        kind, size = saved["format"].split("-")[:2]  # "raven-large-v1", "usr2-large-v1"
        units = [l.split()[0] for l in (HERE / "unigram1000_units.txt").read_text(encoding="utf-8").splitlines()]
        self.token_list = ["<blank>"] + units + ["<eos>"]
        odim = len(self.token_list)
        with _skip_init():
            self.model = Model(odim, size, kind)
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["weights"].items()})
        del saved
        self.model.eval()
        self.model.encoder.to(self.enc_device)
        self.personal_vsr = self.personal_lm = False
        self._tok = Tok(self.token_list)  # lipflow's tuning code looks for it here
        scorers = self.model.scorers()
        scorers["lm"] = None
        scorers["length_bonus"] = LengthBonus(odim)
        self.beam = BatchBeamSearch(
            beam_size=beam_size, vocab_size=odim, scorers=scorers, sos=odim - 1, eos=odim - 1, token_list=self.token_list,
            weights=dict(decoder=1.0 - ctc_weight, ctc=ctc_weight, lm=0.0, length_bonus=0.0),
            pre_beam_score_key="decoder").to(self.device).eval()

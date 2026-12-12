"""Deepfake detection with wav2vec 2.0, trained on far more kinds of fakes than AASIST.

The model is nii-yamagishilab/wav2vec-large-anti-deepfake (Ge et al., "Post-training for
Deepfake Speech Detection", arXiv:2506.21090): a 24-layer network that first learned what
speech sounds like, then learned real vs. fake from about 56,000 hours of real and 18,000
hours of fake speech. License CC BY-NC-SA 4.0: fine for research and education, not for products.

It downloads once (1.27 GB) to ~/.cache/huggingface and works offline after that. Its model
card loads it with fairseq, which is hard to install on Windows. torchaudio has the same
network built in, so we put the published weights into that instead.

    score = logit(real) - logit(fake)

Above 0 the model thinks "real" is more likely, below 0 "fake". 0 is the model's own dividing
line, so it did not have to be tuned on our recordings.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torchaudio.models import wav2vec2_model
from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict

from pipeline.config import SAMPLE_RATE

REPO = "nii-yamagishilab/wav2vec-large-anti-deepfake"
REVISION = "7ccfcbb27d3098dafeb67596d4bb26e51e4627fc"  # always exactly the version we tested
MAX_PIECE = 20 * SAMPLE_RATE  # longer recordings are scored in pieces, to limit memory


def _read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """The .safetensors format is an 8-byte length, a JSON index, then raw numbers. Reading it
    here saves installing another package. The numbers stay on disk until they are needed."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        index = json.loads(f.read(size))
    index.pop("__metadata__", None)
    data = np.memmap(path, np.uint8, mode="c", offset=8 + size)
    out = {}
    for name, item in index.items():
        if item["dtype"] != "F32":
            raise ValueError(f"{path.name}: unexpected number format {item['dtype']}")
        start, stop = item["data_offsets"]
        out[name] = torch.from_numpy(np.asarray(data[start:stop].view("<f4").reshape(item["shape"])))
    return out


@lru_cache(maxsize=1)
def _model() -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
    weights = _read_safetensors(Path(hf_hub_download(REPO, "model.safetensors", revision=REVISION)))
    network = wav2vec2_model(
        extractor_mode="layer_norm", extractor_conv_layer_config=None, extractor_conv_bias=True,
        encoder_embed_dim=1024, encoder_projection_dropout=0.0, encoder_pos_conv_kernel=128,
        encoder_pos_conv_groups=16, encoder_num_layers=24, encoder_num_heads=16, encoder_attention_dropout=0.0,
        encoder_ff_interm_features=4096, encoder_ff_interm_dropout=0.0, encoder_dropout=0.0,
        encoder_layer_norm_first=True, encoder_layer_drop=0.0, aux_num_out=None,
    )
    prefix = "m_ssl.model."
    speech = _convert_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
    network.load_state_dict(speech, assign=True)  # strict: refuses to run with any part missing
    return network.eval(), weights["proj_fc.weight"], weights["proj_fc.bias"]


def pieces(wav: np.ndarray) -> list[np.ndarray]:
    return np.array_split(wav, int(np.ceil(len(wav) / MAX_PIECE)))


def score_pieces(wav: np.ndarray) -> np.ndarray:
    """One real-vs-fake score per piece (a normal login is one piece)."""
    network, weight, bias = _model()
    scores = []
    with torch.inference_mode():
        for piece in pieces(wav):
            x = torch.from_numpy(np.ascontiguousarray(piece)).float()[None]
            x = F.layer_norm(x, x.shape)  # makes the volume irrelevant
            fake, real = F.linear(network(x)[0].mean(dim=1), weight, bias)[0].tolist()
            scores.append(real - fake)
    return np.array(scores)


def warm_up() -> None:
    _model()

"""Speaker verification with ECAPA-TDNN (SpeechBrain)."""
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import SpeakerRecognition
from speechbrain.utils.fetching import LocalStrategy

from pipeline.config import ROOT


@lru_cache(maxsize=1)
def _model() -> SpeakerRecognition:
    return SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"),
        local_strategy=LocalStrategy.COPY,  # symlinks fail on Windows
    )


def embed(wav: np.ndarray) -> torch.Tensor:
    """16 kHz mono waveform -> unit-length 192-dim speaker embedding."""
    with torch.no_grad():
        emb = _model().encode_batch(torch.from_numpy(wav).float().unsqueeze(0))
    return F.normalize(emb.squeeze(), dim=0)


def similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity of two embeddings (-1..1, higher = same speaker)."""
    return F.cosine_similarity(a, b, dim=0).item()


def warm_up() -> None:
    _model()

"""Spoof / deepfake detection with AASIST (pretrained on ASVspoof 2019 LA).

Needs the AASIST repo cloned to detection/aasist (see README).
"""
import json
import sys
from functools import lru_cache

import numpy as np
import torch

from pipeline.config import ROOT

AASIST_DIR = ROOT / "detection" / "aasist"
WINDOW = 64600  # ~4 s at 16 kHz, AASIST's training input length


@lru_cache(maxsize=1)
def _model() -> torch.nn.Module:
    if not AASIST_DIR.exists():
        raise RuntimeError("AASIST not found. Run: git clone https://github.com/clovaai/aasist.git detection/aasist")
    sys.path.insert(0, str(AASIST_DIR))
    from models.AASIST import Model  # noqa: E402

    config = json.loads((AASIST_DIR / "config" / "AASIST.conf").read_text())["model_config"]
    model = Model(config)
    weights = AASIST_DIR / "models" / "weights" / "AASIST.pth"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def _windows(wav: np.ndarray) -> list[np.ndarray]:
    """Split into 4 s windows; repeat-pad short audio like AASIST's own loader."""
    if len(wav) <= WINDOW:
        return [np.tile(wav, int(np.ceil(WINDOW / len(wav))))[:WINDOW]]
    chunks = [wav[i:i + WINDOW] for i in range(0, len(wav), WINDOW)]
    if len(chunks[-1]) < WINDOW // 2:  # drop a short tail instead of padding it
        chunks = chunks[:-1]
    return [np.tile(c, int(np.ceil(WINDOW / len(c))))[:WINDOW] for c in chunks]


def spoof_score(wav: np.ndarray) -> float:
    """Bona fide score: higher = more likely real speech. Averaged over 4 s windows."""
    batch = torch.from_numpy(np.stack(_windows(wav))).float()
    with torch.no_grad():
        _, logits = _model()(batch)
    return logits[:, 1].mean().item()


def warm_up() -> None:
    _model()

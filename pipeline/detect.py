"""Spoof detection (AASIST): is this real human speech, or AI-generated?

Give it the microphone recording exactly as captured, NOT one that has been through
preprocess.py. preprocess.py trims silence, and AASIST depends on that silence: trimming
dropped our five real ASVspoof clips from about +5 to below 0. For the same reason, users
should wait about a second before they start speaking.

Needs the AASIST repo cloned to detection/aasist (see README).
"""
import importlib.util
import json
from functools import lru_cache

import librosa
import numpy as np
import torch

from pipeline.audio import load_untrimmed
from pipeline.config import ROOT, SAMPLE_RATE

AASIST_DIR = ROOT / "detection" / "aasist"
NUM_SAMPLES = 64600  # ~4 s at 16 kHz, the input length AASIST was trained on
MAX_LEAD = 2.0  # seconds of silence kept before the first word


@lru_cache(maxsize=1)
def _model() -> torch.nn.Module:
    if not AASIST_DIR.exists():
        raise FileNotFoundError(
            "AASIST not found. Run: git clone https://github.com/clovaai/aasist.git detection/aasist"
        )
    # Load the one file we need, so AASIST's utils.py and main.py stay off our import path.
    spec = importlib.util.spec_from_file_location("aasist_model", AASIST_DIR / "models" / "AASIST.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = json.loads((AASIST_DIR / "config" / "AASIST.conf").read_text())["model_config"]
    model = module.Model(config)
    weights = AASIST_DIR / "models" / "weights" / "AASIST.pth"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def _window(wav: np.ndarray) -> np.ndarray:
    """Cut or repeat a clip to the ~4 s AASIST expects."""
    # AASIST only hears the first 4 s, so a long pause at the start would hide the speech.
    _, (speech_start, _) = librosa.effects.trim(wav, top_db=30)
    wav = wav[max(0, speech_start - int(MAX_LEAD * SAMPLE_RATE)):]
    repeats = int(np.ceil(NUM_SAMPLES / len(wav)))
    return np.tile(wav, repeats)[:NUM_SAMPLES]


def spoof_score(path) -> float:
    """Bona fide score for an audio file. Higher = more likely real speech."""
    x = torch.from_numpy(_window(load_untrimmed(path))).float().unsqueeze(0)
    with torch.no_grad():
        _, logits = _model()(x)
    return logits[0, 1].item()  # index 1 = bona fide


def warm_up() -> None:
    _model()

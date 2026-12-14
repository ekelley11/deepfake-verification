"""Deepfake detection: is this real human speech, or AI-generated?

The app uses analyze(path), which runs the detector named by DEEPFAKE_METHOD in config.py:
  wav2vec2       the current one, in pipeline/wav2vec.py
  original       AASIST, the first one we used. Kept for before/after comparisons.
  multi_window   AASIST on overlapping windows

The rest of this file is AASIST.

Give either one the microphone recording exactly as captured, NOT one that has been through
preprocess.py. preprocess.py trims silence, and AASIST depends on that silence: trimming
dropped our five real ASVspoof clips from about +5 to below 0. For the same reason, users
should wait about a second before they start speaking.

Two ways to score a recording with AASIST:
  original       one score for the first ~4 s. spoof_score(path) is a shortcut for it.
  multi_window   scores overlapping ~4 s windows across the whole recording, then combines them.

Scores are raw network outputs (logits), not probabilities: only their order and the
calibrated threshold mean anything.

AASIST needs its repo cloned to detection/aasist (see README).
"""
import importlib.util
import json
import time
from dataclasses import dataclass
from functools import lru_cache

import librosa
import numpy as np
import torch

from pipeline import wav2vec
from pipeline.audio import HOP, load_untrimmed, speech_mask
from pipeline.config import (
    AASIST_AGGREGATION, DEEPFAKE_METHOD, MIN_WINDOW_SPEECH, ROOT, SAMPLE_RATE, WINDOW_STRIDE_SECONDS,
)

AASIST_DIR = ROOT / "detection" / "aasist"
NUM_SAMPLES = 64600  # ~4 s at 16 kHz, the input length AASIST was trained on
MAX_LEAD = 2.0  # seconds of silence kept before the first word
BATCH = 8  # windows scored at once; keeps memory flat on long recordings

METHODS = ("wav2vec2", "original", "multi_window")
NAMES = {"wav2vec2": "wav2vec 2.0", "original": "AASIST", "multi_window": "AASIST, whole recording"}
AGGREGATIONS = {
    "mean": np.mean,
    "median": np.median,
    "min": np.min,  # strictest: one fake-sounding window is enough to fail
    "max": np.max,
}


@dataclass(frozen=True)
class SpoofResult:
    """Every number for one recording. Higher = more likely real speech."""
    score: float                       # the one compared with the threshold
    method: str
    aggregation: str
    window_scores: tuple[float, ...]
    window_starts: tuple[float, ...]   # seconds
    mean: float
    median: float
    minimum: float
    maximum: float
    std: float
    n_windows: int
    seconds: float                     # total inference time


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
    return model.eval().to(_device())


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _score_batch(windows: np.ndarray) -> np.ndarray:
    """(n, NUM_SAMPLES) waveforms -> n bona fide scores."""
    scores = []
    with torch.inference_mode():
        for i in range(0, len(windows), BATCH):
            _, logits = _model()(torch.from_numpy(windows[i:i + BATCH]).float().to(_device()))
            scores.append(logits[:, 1].cpu().numpy())  # index 1 = bona fide
    return np.concatenate(scores)


def _fill(wav: np.ndarray) -> np.ndarray:
    """Cut or repeat a clip to exactly the length AASIST expects."""
    return np.tile(wav, int(np.ceil(NUM_SAMPLES / len(wav))))[:NUM_SAMPLES]


def _window(wav: np.ndarray) -> np.ndarray:
    """Cut or repeat a clip to the ~4 s AASIST expects."""
    # AASIST only hears the first 4 s, so a long pause at the start would hide the speech.
    _, (speech_start, _) = librosa.effects.trim(wav, top_db=30)
    return _fill(wav[max(0, speech_start - int(MAX_LEAD * SAMPLE_RATE)):])


def window_starts(n_samples: int, stride: int) -> list[int]:
    """Evenly spaced window starts, about `stride` apart.

    The first window starts at 0 and the last ends exactly at the end of the recording.
    Spreading them evenly avoids two nearly identical windows at the end, which would count
    the last seconds twice.
    """
    if stride <= 0:
        raise ValueError("stride must be positive")
    last = n_samples - NUM_SAMPLES
    if last <= 0:
        return [0]
    steps = max(1, int(np.ceil(last / stride - 0.25)))  # allow a gap up to 25% over the stride
    return [int(round(i * last / steps)) for i in range(steps + 1)]


def segment(wav: np.ndarray, stride_seconds: float = WINDOW_STRIDE_SECONDS) -> tuple[np.ndarray, list[int]]:
    """Overlapping windows that contain enough speech, plus where each one starts."""
    starts = window_starts(len(wav), int(round(stride_seconds * SAMPLE_RATE)))
    speech = speech_mask(wav)
    seconds = [speech[s // HOP:(s + NUM_SAMPLES) // HOP].sum() * HOP / SAMPLE_RATE for s in starts]
    if max(seconds, default=0) <= 0:
        raise ValueError("No speech in the recording.")
    # If no window has enough speech, judge the one with the most rather than nothing.
    need = min(MIN_WINDOW_SPEECH, max(seconds))
    kept = [s for s, sec in zip(starts, seconds) if sec >= need]
    return np.stack([_fill(wav[s:s + NUM_SAMPLES]) for s in kept]), kept


def aggregate(scores, how: str = AASIST_AGGREGATION) -> float:
    if how not in AGGREGATIONS:
        raise ValueError(f"Unknown aggregation {how!r}. Choose from {', '.join(AGGREGATIONS)}.")
    if len(scores) == 0:
        raise ValueError("No window scores to combine.")
    return float(AGGREGATIONS[how](scores))


def analyze(path, method: str = DEEPFAKE_METHOD, aggregation: str = AASIST_AGGREGATION) -> SpoofResult:
    """Score a recording and report every window."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Choose from {', '.join(METHODS)}.")
    wav = load_untrimmed(path)
    warm_up(method)  # load before timing, so the first recording isn't charged for it
    started = time.perf_counter()
    if method == "wav2vec2":
        aggregation = "min"  # only matters over 20 s: one fake-sounding piece is enough to fail
        scores = wav2vec.score_pieces(wav)
        starts = np.cumsum([0, *(len(p) for p in wav2vec.pieces(wav)[:-1])])
    elif method == "original":
        scores, starts = _score_batch(_window(wav)[None]), [0]
    else:
        windows, starts = segment(wav)
        scores = _score_batch(windows)
    seconds = time.perf_counter() - started
    return SpoofResult(
        score=float(scores[0]) if method == "original" else aggregate(scores, aggregation),
        method=method,
        aggregation="none" if len(scores) == 1 and method != "multi_window" else aggregation,
        window_scores=tuple(float(s) for s in scores),
        window_starts=tuple(s / SAMPLE_RATE for s in starts),
        mean=float(scores.mean()), median=float(np.median(scores)),
        minimum=float(scores.min()), maximum=float(scores.max()), std=float(scores.std()),
        n_windows=len(scores), seconds=seconds,
    )


def spoof_score(path) -> float:
    """Original single-window AASIST score. Higher = more likely real speech."""
    return analyze(path, method="original").score


def warm_up(method: str = DEEPFAKE_METHOD) -> None:
    (wav2vec.warm_up if method == "wav2vec2" else _model)()

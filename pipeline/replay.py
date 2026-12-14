"""Replay detection (LFCC-GMM): is this a person at the microphone, or a loudspeaker?

AASIST looks for AI-generated speech. A recording of a real voice played from a phone is not
AI-generated, so it needs its own detector. Two Gaussian Mixture Models are trained on LFCC
features (pipeline/features.py): one on live speech, one on replayed speech. A GMM describes
"what these sounds usually look like" as a sum of bell curves. A new recording gets

    replay score = average log-likelihood under the LIVE model
                 - average log-likelihood under the REPLAY model

averaged over frames, so long and short recordings are comparable. Higher = more like live
speech, lower = more like a loudspeaker. It is a log-likelihood ratio, not a probability.

There is no model in the repo, because it is trained on the team's own recordings:
    python scripts/train_replay.py --dataset app
    python scripts/calibrate_replay.py --dataset app
"""
import json
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
from sklearn.mixture import GaussianMixture

from pipeline import config
from pipeline.audio import load_untrimmed, speech_mask
from pipeline.features import LfccConfig, lfcc

FORMAT_VERSION = 1
CLASSES = ("live", "replay")


class ReplayUnavailable(RuntimeError):
    """The replay detector can't give a verdict: no model, or no calibrated threshold."""


@dataclass(frozen=True)
class GmmConfig:
    # The ASVspoof baseline uses 512 components, for thousands of training files. A few dozen
    # team recordings support far fewer, so the default is small.
    n_components: int = 16
    covariance_type: str = "diag"
    max_iter: int = 100
    tol: float = 1e-3
    reg_covar: float = 1e-3        # keeps bell curves from collapsing onto a few frames
    init: str = "kmeans"           # "random_from_data" is much faster with 512 components
    seed: int = config.RANDOM_SEED
    max_frames: int = 1_000_000    # per class, spread evenly over recordings (memory limit)
    # Learn from speech frames only. The pauses describe the room, not the loudspeaker, and
    # a small training set would happily learn "that room = replay".
    speech_only: bool = True
    # Also train on copies of every clip raised by this many semitones. Loudspeakers lose
    # bass, but a higher-pitched voice has little bass to begin with: trained on low voices
    # only, the detector mistook higher ones for replays (scripts/test_pitch_robustness.py).
    pitch_shifts: tuple[float, ...] = (3, 6, 9)

    def __post_init__(self):
        object.__setattr__(self, "pitch_shifts", tuple(self.pitch_shifts))  # JSON gives a list


@dataclass(frozen=True)
class ReplayResult:
    status: str                    # "pass", "fail", "unavailable" or "error"
    score: float | None
    threshold: float | None
    seconds: float
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def features(wav: np.ndarray, lfcc_cfg: LfccConfig, speech_only: bool) -> np.ndarray:
    feats = lfcc(wav, lfcc_cfg)
    if speech_only:
        mask = speech_mask(wav, lfcc_cfg.frame_length, lfcc_cfg.hop_length)[: len(feats)]
        if not mask.any():
            raise ValueError("No speech in the recording.")
        feats = feats[mask]
    return feats


def shift_pitch(wav: np.ndarray, semitones: float) -> np.ndarray:
    if not semitones:
        return wav
    out = librosa.effects.pitch_shift(wav, sr=config.SAMPLE_RATE, n_steps=semitones)
    return out / np.abs(out).max()


def training_features(wav: np.ndarray, lfcc_cfg: LfccConfig, gmm_cfg: GmmConfig) -> np.ndarray:
    """Features of the clip plus its pitch-shifted copies. Only for training, never for scoring."""
    return np.vstack([features(shift_pitch(wav, s), lfcc_cfg, gmm_cfg.speech_only)
                      for s in (0, *gmm_cfg.pitch_shifts)])


@dataclass
class ReplayModel:
    gmms: dict[str, GaussianMixture]
    lfcc_cfg: LfccConfig
    gmm_cfg: GmmConfig
    threshold: float | None = None
    metadata: dict = field(default_factory=dict)

    def score_features(self, feats: np.ndarray) -> float:
        return float(self.gmms["live"].score(feats) - self.gmms["replay"].score(feats))

    def score_wave(self, wav: np.ndarray) -> float:
        return self.score_features(features(wav, self.lfcc_cfg, self.gmm_cfg.speech_only))

    def score(self, path) -> float:
        return self.score_wave(load_untrimmed(path))

    def save(self, path: Path = config.REPLAY_MODEL) -> None:
        """Plain numbers plus JSON settings: unlike a pickle, loading it can't run code."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for name, g in self.gmms.items():
            for part in ("weights_", "means_", "covariances_", "precisions_cholesky_"):
                arrays[f"{name}.{part}"] = getattr(g, part)
        info = {
            "format": FORMAT_VERSION, "lfcc": self.lfcc_cfg.to_dict(), "gmm": asdict(self.gmm_cfg),
            "threshold": self.threshold, "metadata": self.metadata,
        }
        np.savez_compressed(path, info=np.array(json.dumps(info)), **arrays)

    @classmethod
    def load(cls, path: Path = config.REPLAY_MODEL) -> "ReplayModel":
        path = Path(path)
        if not path.exists():
            raise ReplayUnavailable("The replay detector isn't trained. Run scripts/train_replay.py.")
        try:
            with np.load(path, allow_pickle=False) as z:
                info = json.loads(str(z["info"]))
                if info["format"] != FORMAT_VERSION:
                    raise ValueError(f"model format {info['format']}, expected {FORMAT_VERSION}")
                gmm_cfg = GmmConfig(**info["gmm"])
                gmms = {}
                for name in CLASSES:
                    g = _new_gmm(gmm_cfg)
                    for part in ("weights_", "means_", "covariances_", "precisions_cholesky_"):
                        setattr(g, part, z[f"{name}.{part}"])
                    g.n_features_in_ = g.means_.shape[1]
                    gmms[name] = g
                lfcc_cfg = LfccConfig(**info["lfcc"])
        except Exception as e:
            raise ReplayUnavailable(f"The replay model file is damaged; train it again ({e}).") from e
        return cls(gmms, lfcc_cfg, gmm_cfg, info["threshold"], info["metadata"])


def _new_gmm(cfg: GmmConfig) -> GaussianMixture:
    return GaussianMixture(
        n_components=cfg.n_components, covariance_type=cfg.covariance_type, max_iter=cfg.max_iter,
        tol=cfg.tol, reg_covar=cfg.reg_covar, init_params=cfg.init, random_state=cfg.seed,
    )


def train(frames: dict[str, list[np.ndarray]], lfcc_cfg: LfccConfig = LfccConfig(),
          gmm_cfg: GmmConfig = GmmConfig()) -> ReplayModel:
    """Fit both GMMs. `frames` = {"live": [features per recording], "replay": [...]}."""
    gmms = {}
    for name in CLASSES:
        if not frames.get(name):
            raise ValueError(f"No {name} recordings to train on.")
        x = np.vstack(frames[name])
        if len(x) > gmm_cfg.max_frames:
            rng = np.random.default_rng(gmm_cfg.seed)
            x = x[np.sort(rng.choice(len(x), gmm_cfg.max_frames, replace=False))]
        if len(x) < 10 * gmm_cfg.n_components:
            raise ValueError(
                f"Only {len(x)} {name} frames for {gmm_cfg.n_components} components. "
                "Record more clips or use fewer components."
            )
        gmms[name] = _new_gmm(gmm_cfg).fit(x)
    return ReplayModel(gmms, lfcc_cfg, gmm_cfg)


@lru_cache(maxsize=2)
def _cached(path: str, modified: float) -> ReplayModel:
    return ReplayModel.load(path)


def load_model(path: Path | None = None) -> ReplayModel:
    """The trained model, read from disk once (and again if the file changes)."""
    path = Path(path or config.REPLAY_MODEL)
    if not path.exists():
        return ReplayModel.load(path)  # raises the explanation
    return _cached(str(path), path.stat().st_mtime)


def threshold_for(model: ReplayModel) -> float:
    value = config.REPLAY_THRESHOLD if config.REPLAY_THRESHOLD is not None else model.threshold
    if value is None:
        raise ReplayUnavailable("The replay detector isn't calibrated. Run scripts/calibrate_replay.py.")
    return float(value)


def replay_score(path) -> float:
    """Live-vs-replay log-likelihood ratio. Higher = more likely a live person."""
    return load_model().score(path)


def check_replay(path) -> ReplayResult:
    """Score a recording against the threshold. Never raises: problems come back as a status,
    and the login treats every status except "pass" as a refusal."""
    started = time.perf_counter()
    score = threshold = None
    try:
        model = load_model()
        threshold = threshold_for(model)
        score = model.score(path)
        if not np.isfinite(score):
            raise ValueError("the score is not a number")
        status, detail = ("pass" if score >= threshold else "fail"), ""
    except ReplayUnavailable as e:
        status, detail = "unavailable", str(e)
    except Exception as e:
        status, detail, score = "error", str(e), None
    return ReplayResult(status, score, threshold, time.perf_counter() - started, detail)


def warm_up() -> None:
    try:
        threshold_for(load_model())
    except ReplayUnavailable as e:
        print(f"WARNING: {e} Logins will be refused until then.")


def cross_val_scores(frames: list[np.ndarray], is_live, folds, lfcc_cfg: LfccConfig = LfccConfig(),
                     gmm_cfg: GmmConfig = GmmConfig(), train_frames: list[np.ndarray] | None = None) -> np.ndarray:
    """Score every recording with a model that never saw it: train on the other folds.

    `frames` are scored; `train_frames` (default: the same) are learned from.
    """
    learn = frames if train_frames is None else train_frames
    is_live = np.asarray(is_live, dtype=bool)
    scores = np.full(len(frames), np.nan)
    for test in folds:
        rest = np.setdiff1d(np.arange(len(frames)), test)
        model = train({"live": [learn[i] for i in rest if is_live[i]],
                       "replay": [learn[i] for i in rest if not is_live[i]]}, lfcc_cfg, gmm_cfg)
        for i in test:
            scores[i] = model.score_features(frames[i])
    return scores

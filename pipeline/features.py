"""LFCC features: a compact description of a recording's sound, frame by frame.

LFCC = Linear Frequency Cepstral Coefficients. For every short slice (frame) of audio:
  1. take the power spectrum (how much energy is at each frequency),
  2. add it up inside evenly spaced (linear) frequency bands,
  3. take the log, because hearing and loudspeaker coloration are both multiplicative,
  4. apply a DCT, which packs the shape of the spectrum into ~20 numbers,
  5. add deltas and double deltas: how those numbers change over time.

Unlike MFCCs, the bands are evenly spaced, so the high frequencies are described in as
much detail as the low ones. Loudspeakers mostly give themselves away there.

The defaults are those of the official ASVspoof 2021 Physical Access LFCC-GMM baseline:
https://github.com/asvspoof-challenge/2021/tree/main/PA/Baseline-LFCC-GMM
(30 ms window, 15 ms shift, 1024-point FFT, 70 filters, 19 coefficients + the 0th, 0-8 kHz).
"""
from dataclasses import asdict, dataclass

import librosa
import numpy as np
from scipy.fft import dct

EPS = 2.2204e-16


@dataclass(frozen=True)
class LfccConfig:
    sample_rate: int = 16000
    frame_ms: float = 30.0
    hop_ms: float = 15.0
    n_fft: int = 1024
    n_filters: int = 70
    n_coeffs: int = 20          # 19 + the 0th
    low_hz: float = 0.0
    high_hz: float = 8000.0
    deltas: int = 2             # 0 = static only, 1 = + delta, 2 = + delta and double delta
    include_energy: bool = True  # keep the 0th coefficient (overall log energy)

    def __post_init__(self):
        if self.deltas not in (0, 1, 2):
            raise ValueError("deltas must be 0, 1 or 2")
        if not 0 <= self.low_hz < self.high_hz <= self.sample_rate / 2:
            raise ValueError("need 0 <= low_hz < high_hz <= sample_rate / 2")
        if self.n_coeffs > self.n_filters:
            raise ValueError("n_coeffs cannot exceed n_filters")
        if self.frame_length > self.n_fft:
            raise ValueError("n_fft must be at least one frame long")

    @property
    def frame_length(self) -> int:
        return int(round(self.sample_rate * self.frame_ms / 1000))

    @property
    def hop_length(self) -> int:
        return int(round(self.sample_rate * self.hop_ms / 1000))

    @property
    def n_features(self) -> int:
        return (self.n_coeffs - (not self.include_energy)) * (self.deltas + 1)

    def to_dict(self) -> dict:
        return asdict(self)


def linear_filter_bank(cfg: LfccConfig) -> np.ndarray:
    """Triangular filters evenly spaced from low_hz to high_hz: (n_filters, n_fft // 2 + 1)."""
    freqs = np.linspace(0, cfg.sample_rate / 2, cfg.n_fft // 2 + 1)
    edges = np.linspace(cfg.low_hz, cfg.high_hz, cfg.n_filters + 2)
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (freqs - left) / (center - left)
    falling = (right - freqs) / (right - center)
    return np.maximum(0.0, np.minimum(rising, falling))


def delta(x: np.ndarray) -> np.ndarray:
    """Frame-to-frame change: next frame minus previous frame (edges repeat)."""
    padded = np.pad(x, ((1, 1), (0, 0)), mode="edge")
    return padded[2:] - padded[:-2]


def lfcc(wav: np.ndarray, cfg: LfccConfig = LfccConfig()) -> np.ndarray:
    """Mono waveform at cfg.sample_rate -> (n_frames, cfg.n_features) float32 array.

    Nothing is trimmed, denoised or mean-normalized: a loudspeaker's coloration is a nearly
    constant offset in these numbers, so cepstral mean normalization would erase the clue.
    """
    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim != 1:
        raise ValueError("lfcc expects mono audio")
    if len(wav) < cfg.frame_length:
        raise ValueError("Recording is too short to analyze.")
    frames = librosa.util.frame(wav, frame_length=cfg.frame_length, hop_length=cfg.hop_length).T
    power = np.abs(np.fft.rfft(frames * np.hamming(cfg.frame_length), cfg.n_fft)) ** 2
    log_energy = np.log10(power @ linear_filter_bank(cfg).T + EPS)
    static = dct(log_energy, type=2, norm="ortho", axis=1)[:, : cfg.n_coeffs]
    if not cfg.include_energy:
        static = static[:, 1:]
    parts = [static]
    for _ in range(cfg.deltas):
        parts.append(delta(parts[-1]))
    return np.hstack(parts).astype(np.float32)

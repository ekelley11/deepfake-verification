"""Load a recording for the deepfake check, Whisper and the replay detector: 16 kHz, mono, full volume, NOT trimmed."""
import librosa
import numpy as np

from pipeline.config import MAX_CLIPPED_SHARE, MIN_SPEECH_SECONDS, SAMPLE_RATE

FRAME, HOP = 480, 240  # 30 ms frames every 15 ms
SPEECH_DB = 30  # frames within this many dB of the loudest one count as speech


def load_untrimmed(path) -> np.ndarray:
    try:
        wav, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    except Exception as e:  # librosa raises a different type for every broken format
        raise ValueError(f"Couldn't read the recording ({type(e).__name__}).") from e
    if len(wav) and not np.isfinite(wav).all():
        raise ValueError("The recording contains invalid samples.")
    peak = np.abs(wav).max() if len(wav) else 0.0
    if peak < 1e-4:
        raise ValueError("No sound in the recording. Check the microphone and try again.")
    return wav / peak  # AASIST scores real speech lower when it is quiet


def speech_mask(wav: np.ndarray, frame: int = FRAME, hop: int = HOP) -> np.ndarray:
    """True for every frame loud enough to be speech."""
    if len(wav) < frame:
        return np.zeros(0, dtype=bool)
    frames = librosa.util.frame(wav, frame_length=frame, hop_length=hop)
    level = 10 * np.log10((frames.astype(np.float64) ** 2).mean(axis=0) + 1e-12)
    return (level > level.max() - SPEECH_DB) & (level > -100)


def quality_issue(path) -> str | None:
    """Why this recording is too poor to judge, or None if it is fine."""
    try:
        wav = load_untrimmed(path)
    except ValueError as e:
        return str(e)
    if speech_mask(wav).sum() * HOP / SAMPLE_RATE < MIN_SPEECH_SECONDS:
        return f"Too little speech (need at least {MIN_SPEECH_SECONDS:g} s)."
    if np.mean(np.abs(wav) > 0.999) > MAX_CLIPPED_SHARE:  # wav is peak-normalized
        return "The recording is distorted (too loud). Move back from the microphone."
    return None

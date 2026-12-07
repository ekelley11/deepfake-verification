"""Load a recording for AASIST and Whisper: 16 kHz, mono, full volume, NOT trimmed."""
import librosa
import numpy as np

from pipeline.config import SAMPLE_RATE


def load_untrimmed(path) -> np.ndarray:
    wav, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    peak = np.abs(wav).max() if len(wav) else 0.0
    if peak < 1e-4:
        raise ValueError("No sound in the recording. Check the microphone and try again.")
    return wav / peak  # AASIST scores real speech lower when it is quiet

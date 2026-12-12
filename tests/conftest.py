"""Shared fixtures. All audio here is synthetic noise and tones: these tests check that the
software works, NOT how accurate any detector is. For accuracy see scripts/compare_pipelines.py."""
import numpy as np
import pytest
import soundfile as sf

SR = 16000


def fake_speech(seconds=3.0, seed=0, bass=True, lead=0.3):
    """Bursts of buzzy noise with pauses. `bass=False` removes the lows, like a phone speaker."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    voice = sum(np.sin(2 * np.pi * 110 * k * t + rng.uniform(0, 6)) / k for k in range(1, 20))
    wav = (voice + 0.3 * rng.standard_normal(n)) * (np.sin(2 * np.pi * 1.5 * t) > -0.6)
    if not bass:
        spectrum = np.fft.rfft(wav)
        spectrum[np.fft.rfftfreq(n, 1 / SR) < 400] = 0
        wav = np.fft.irfft(spectrum, n)
    wav[: int(lead * SR)] = 0
    wav += 1e-4 * rng.standard_normal(n)
    return 0.3 * wav / np.abs(wav).max()


@pytest.fixture
def wav_file(tmp_path):
    def make(wav, name="clip.wav", sr=SR):
        path = tmp_path / name
        sf.write(path, wav, sr)
        return path
    return make


@pytest.fixture(scope="session")
def tiny_model():
    """A replay model trained on synthetic clips."""
    from pipeline import replay
    from pipeline.features import LfccConfig

    lfcc_cfg, gmm_cfg = LfccConfig(), replay.GmmConfig(n_components=2, pitch_shifts=())
    frames = {"live": [replay.features(fake_speech(seed=i), lfcc_cfg, True) for i in range(4)],
              "replay": [replay.features(fake_speech(seed=i, bass=False), lfcc_cfg, True) for i in range(4)]}
    model = replay.train(frames, lfcc_cfg, gmm_cfg)
    model.threshold = 0.0
    return model


@pytest.fixture
def installed_model(tiny_model, tmp_path, monkeypatch):
    """The synthetic model, saved where the app looks for it."""
    from pipeline import config
    path = tmp_path / "models" / "replay.npz"
    monkeypatch.setattr(config, "REPLAY_MODEL", path)
    monkeypatch.setattr(config, "REPLAY_THRESHOLD", None)
    tiny_model.save(path)
    return path

"""The wav2vec 2.0 deepfake check. Everything but the last test uses a stand-in network."""
import json

import numpy as np
import pytest
import torch
from conftest import SR, fake_speech
from huggingface_hub import try_to_load_from_cache

from pipeline import config, detect, wav2vec


def stand_in(real_minus_fake):
    """A network whose answer is always the same."""
    network = lambda x: (torch.ones(1, 5, 4), None)
    return network, torch.zeros(2, 4), torch.tensor([0.0, real_minus_fake])  # index 0 = fake, 1 = real


def test_the_app_uses_it_with_the_models_own_threshold():
    assert config.DEEPFAKE_METHOD == "wav2vec2" and config.SPOOF_THRESHOLD == 0.0
    assert set(config.SPOOF_THRESHOLDS) == set(detect.METHODS) == set(detect.NAMES)


@pytest.mark.parametrize("answer", [3.5, -3.5])
def test_score_is_real_minus_fake(monkeypatch, wav_file, answer):
    monkeypatch.setattr(wav2vec, "_model", lambda: stand_in(answer))
    r = detect.analyze(wav_file(fake_speech(4.0)))
    assert (r.score, r.method, r.aggregation, r.n_windows) == (pytest.approx(answer), "wav2vec2", "none", 1)


def test_one_fake_piece_fails_a_long_recording(monkeypatch, wav_file):
    monkeypatch.setattr(detect.wav2vec, "warm_up", lambda: None)
    monkeypatch.setattr(wav2vec, "score_pieces", lambda wav: np.array([5.0, -4.0, 6.0]))
    r = detect.analyze(wav_file(fake_speech(45.0)))
    assert r.score == -4.0 and r.aggregation == "min" and r.window_starts == (0.0, 15.0, 30.0)


@pytest.mark.parametrize("seconds,count", [(1, 1), (20, 1), (20.1, 2), (45, 3)])
def test_pieces_keep_all_the_audio(seconds, count):
    wav = np.arange(int(seconds * SR))
    parts = wav2vec.pieces(wav)
    assert len(parts) == count and max(map(len, parts)) <= wav2vec.MAX_PIECE
    assert np.array_equal(np.concatenate(parts), wav)


def test_reading_the_weights_file(tmp_path):
    a, b = np.arange(6, dtype="<f4").reshape(2, 3), np.array([7.5], dtype="<f4")
    index = json.dumps({"__metadata__": {"x": "y"}, "a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
                        "b": {"dtype": "F32", "shape": [1], "data_offsets": [24, 28]}}).encode()
    path = tmp_path / "w.safetensors"
    path.write_bytes(len(index).to_bytes(8, "little") + index + a.tobytes() + b.tobytes())
    out = wav2vec._read_safetensors(path)
    assert set(out) == {"a", "b"} and np.array_equal(out["a"], a) and out["b"].item() == 7.5
    other = tmp_path / "other.safetensors"
    other.write_bytes(path.read_bytes().replace(b"F32", b"F16"))
    with pytest.raises(ValueError, match="number format"):
        wav2vec._read_safetensors(other)


downloaded = isinstance(try_to_load_from_cache(wav2vec.REPO, "model.safetensors", revision=wav2vec.REVISION), str)


@pytest.mark.skipif(not downloaded, reason="wav2vec 2.0 model not downloaded")
def test_real_network_ignores_volume():
    wav = fake_speech(3.0)
    loud, quiet = wav2vec.score_pieces(wav), wav2vec.score_pieces(wav * 0.1)
    assert np.isfinite(loud).all() and np.allclose(loud, quiet, atol=0.05)

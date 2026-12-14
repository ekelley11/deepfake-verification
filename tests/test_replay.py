"""LFCC features, GMM training, and the replay check."""
from dataclasses import replace

import numpy as np
import pytest
from conftest import SR, fake_speech

from pipeline import config, replay
from pipeline.features import LfccConfig, delta, lfcc, linear_filter_bank


# ---------------------------------------------------------------- LFCC
def test_lfcc_shape_matches_asvspoof_baseline():
    cfg = LfccConfig()
    out = lfcc(fake_speech(2.0), cfg)
    assert (cfg.frame_length, cfg.hop_length) == (480, 240)
    assert out.shape == (1 + (2 * SR - 480) // 240, 60)
    assert out.dtype == np.float32 and np.isfinite(out).all()


def test_lfcc_options_change_the_size():
    wav = fake_speech(1.0)
    assert lfcc(wav, LfccConfig(deltas=0)).shape[1] == 20
    no_energy = LfccConfig(deltas=1, include_energy=False)
    assert lfcc(wav, no_energy).shape[1] == 38 == no_energy.n_features


def test_filters_are_evenly_spaced_triangles():
    cfg = LfccConfig()
    bank = linear_filter_bank(cfg)
    peaks = bank.argmax(axis=1) * cfg.sample_rate / cfg.n_fft
    assert bank.shape == (70, 513) and (bank >= 0).all() and (bank <= 1).all()
    assert np.allclose(np.diff(peaks), 8000 / 71, atol=cfg.sample_rate / cfg.n_fft + 1)


def test_filter_bank_puts_a_tone_in_the_right_band():
    cfg = LfccConfig()
    tone = np.sin(2 * np.pi * 3000 * np.arange(480) / SR) * np.hamming(480)
    energy = linear_filter_bank(cfg) @ np.abs(np.fft.rfft(tone, cfg.n_fft)) ** 2
    assert abs((energy.argmax() + 1) * 8000 / 71 - 3000) < 8000 / 71


def test_louder_audio_only_moves_the_energy_coefficient():
    wav = fake_speech(1.0)
    a, b = lfcc(wav), lfcc(wav * 2)
    assert np.allclose(b[:, 0] - a[:, 0], np.log10(4) * np.sqrt(70), atol=1e-3)
    assert np.allclose(a[:, 1:], b[:, 1:], atol=1e-3)


def test_delta_of_a_ramp_is_constant():
    ramp = np.arange(6.0)[:, None] * 3
    assert np.allclose(delta(ramp)[1:-1], 6)
    assert np.allclose(delta(np.ones((5, 2))), 0)


@pytest.mark.parametrize("bad", [dict(deltas=3), dict(high_hz=9000), dict(n_coeffs=80), dict(n_fft=256)])
def test_lfcc_rejects_impossible_settings(bad):
    with pytest.raises(ValueError):
        LfccConfig(**bad)


def test_lfcc_rejects_too_short_and_stereo():
    with pytest.raises(ValueError, match="too short"):
        lfcc(np.zeros(100))
    with pytest.raises(ValueError, match="mono"):
        lfcc(np.zeros((2, 16000)))


# ---------------------------------------------------------------- GMM
def test_live_scores_above_replay(tiny_model):
    live = tiny_model.score_wave(fake_speech(seed=50))
    replayed = tiny_model.score_wave(fake_speech(seed=50, bass=False))
    assert live > 0 > replayed


def test_score_does_not_depend_on_duration(tiny_model):
    one = replay.features(fake_speech(seed=7), tiny_model.lfcc_cfg, True)
    assert tiny_model.score_features(np.vstack([one] * 3)) == pytest.approx(tiny_model.score_features(one), abs=1e-4)


def test_training_is_reproducible():
    cfg = replay.GmmConfig(n_components=2, pitch_shifts=())
    frames = {"live": [lfcc(fake_speech(seed=1))], "replay": [lfcc(fake_speech(seed=1, bass=False))]}
    a, b = replay.train(frames, gmm_cfg=cfg), replay.train(frames, gmm_cfg=cfg)
    x = lfcc(fake_speech(seed=9))
    assert a.score_features(x) == b.score_features(x)


def test_training_needs_both_classes_and_enough_frames():
    x = lfcc(fake_speech())
    with pytest.raises(ValueError, match="No replay"):
        replay.train({"live": [x], "replay": []})
    with pytest.raises(ValueError, match="fewer components"):
        replay.train({"live": [x], "replay": [x]}, gmm_cfg=replay.GmmConfig(n_components=500))


def test_training_respects_the_memory_limit(monkeypatch):
    sizes = []

    class Spy:
        def __init__(self, cfg):
            pass

        def fit(self, x):
            sizes.append(len(x))
            return self
    monkeypatch.setattr(replay, "_new_gmm", Spy)
    x = lfcc(fake_speech())
    replay.train({"live": [x] * 5, "replay": [x[:50]]}, gmm_cfg=replay.GmmConfig(n_components=2, max_frames=100))
    assert sizes == [100, 50]


def test_pitch_shifted_copies_are_for_training_only():
    cfg = replay.GmmConfig(pitch_shifts=(3, 6))
    wav = fake_speech(1.0)
    single = replay.features(wav, LfccConfig(), True)
    assert len(replay.training_features(wav, LfccConfig(), cfg)) > 2 * len(single)


def test_cross_validation_never_scores_its_own_training_data(monkeypatch):
    seen = []

    class Spy:
        def __init__(self, used):
            self.used = used

        def score_features(self, f):
            seen.append((float(f[0, 0]), self.used))
            return 0.0

    monkeypatch.setattr(replay, "train", lambda frames, *a: Spy({float(f[0, 0]) for c in frames.values() for f in c}))
    frames = [np.full((1, 1), i) for i in range(6)]
    split = [np.array([0, 3]), np.array([1, 4]), np.array([2, 5])]
    scores = replay.cross_val_scores(frames, [True, True, True, False, False, False], split)
    assert not np.isnan(scores).any() and len(seen) == 6
    assert all(clip not in used and len(used) == 4 for clip, used in seen)


# ---------------------------------------------------------------- saving and checking
def test_save_and_load_give_the_same_scores(tiny_model, tmp_path):
    tiny_model.save(tmp_path / "m.npz")
    again = replay.ReplayModel.load(tmp_path / "m.npz")
    wav = fake_speech(seed=3)
    assert again.score_wave(wav) == pytest.approx(tiny_model.score_wave(wav), abs=1e-9)
    assert (again.lfcc_cfg, again.gmm_cfg, again.threshold) == (tiny_model.lfcc_cfg, tiny_model.gmm_cfg, 0.0)


def test_missing_model_is_unavailable_not_a_pass(tmp_path, monkeypatch, wav_file):
    monkeypatch.setattr(config, "REPLAY_MODEL", tmp_path / "nothing.npz")
    r = replay.check_replay(wav_file(fake_speech()))
    assert r.status == "unavailable" and not r.passed and "train_replay" in r.detail
    with pytest.raises(replay.ReplayUnavailable):
        replay.replay_score(wav_file(fake_speech()))


def test_damaged_model_is_unavailable(installed_model, wav_file):
    installed_model.write_bytes(b"not a model")
    r = replay.check_replay(wav_file(fake_speech()))
    assert r.status == "unavailable" and "damaged" in r.detail


def test_uncalibrated_model_is_unavailable(tiny_model, installed_model, wav_file):
    replace(tiny_model, threshold=None).save(installed_model)
    r = replay.check_replay(wav_file(fake_speech()))
    assert r.status == "unavailable" and "calibrate" in r.detail


def test_check_replay_result(installed_model, wav_file):
    ok = replay.check_replay(wav_file(fake_speech(seed=20), "live.wav"))
    bad = replay.check_replay(wav_file(fake_speech(seed=20, bass=False), "replay.wav"))
    assert (ok.status, bad.status) == ("pass", "fail")
    assert ok.threshold == 0.0 and ok.seconds > 0 and ok.score > bad.score


def test_score_exactly_at_the_threshold_passes(installed_model, wav_file, monkeypatch):
    path = wav_file(fake_speech(seed=21))
    score = replay.replay_score(path)
    monkeypatch.setattr(config, "REPLAY_THRESHOLD", score)
    assert replay.check_replay(path).status == "pass"
    monkeypatch.setattr(config, "REPLAY_THRESHOLD", np.nextafter(score, np.inf))
    assert replay.check_replay(path).status == "fail"


@pytest.mark.parametrize("content", [b"", b"this is not audio"])
def test_broken_audio_is_an_error_not_a_pass(installed_model, tmp_path, content):
    path = tmp_path / "broken.wav"
    path.write_bytes(content)
    assert replay.check_replay(path).status == "error"


def test_silence_is_an_error_not_a_pass(installed_model, wav_file):
    assert replay.check_replay(wav_file(np.zeros(SR * 2))).status == "error"

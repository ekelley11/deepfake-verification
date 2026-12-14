"""Multi-window AASIST. The network is replaced by a stub except in the last tests, which
run only where the AASIST repo has been cloned."""
import numpy as np
import pytest
from conftest import SR, fake_speech

from pipeline import detect
from pipeline.audio import load_untrimmed, quality_issue

N = detect.NUM_SAMPLES
needs_aasist = pytest.mark.skipif(not detect.AASIST_DIR.exists(), reason="AASIST repo not cloned")


@pytest.fixture
def stub(monkeypatch):
    """Score of a window = its mean absolute level, so windows are easy to tell apart."""
    monkeypatch.setattr(detect, "_model", lambda: None)
    monkeypatch.setattr(detect, "_score_batch", lambda w: np.abs(w).mean(axis=1))


@pytest.mark.parametrize("seconds", [4.1, 5, 7.3, 10, 31.7])
def test_windows_cover_the_whole_recording(seconds):
    n, stride = int(seconds * SR), 2 * SR
    starts = detect.window_starts(n, stride)
    assert starts[0] == 0 and starts[-1] + N == n
    gaps = np.diff(starts)
    assert (gaps > 0).all() and (gaps <= stride * 1.25 + 1).all()


def test_short_recording_is_one_repeated_window():
    wav = fake_speech(2.5)
    windows, starts = detect.segment(wav)
    assert starts == [0] and windows.shape == (1, N)
    assert np.array_equal(windows[0][: len(wav)], wav)
    assert np.array_equal(windows[0][len(wav):], wav[: N - len(wav)])


def test_windows_without_speech_are_skipped():
    quiet = 1e-5 * np.random.default_rng(0).standard_normal(8 * SR)
    wav = np.concatenate([fake_speech(4.5), quiet])
    _, kept = detect.segment(wav)
    assert 0 in kept and len(kept) < len(detect.window_starts(len(wav), 2 * SR))
    assert max(kept) < 4.5 * SR


def test_very_little_speech_still_gets_a_window():
    wav = np.zeros(10 * SR)
    wav[5 * SR:5 * SR + SR // 2] = fake_speech(0.5, lead=0)
    _, kept = detect.segment(wav)
    assert len(kept) >= 1


def test_bad_stride():
    with pytest.raises(ValueError):
        detect.window_starts(100000, 0)


def test_aggregation():
    s = [1.0, 2.0, 6.0]
    assert [detect.aggregate(s, h) for h in ("mean", "median", "min", "max")] == [3.0, 2.0, 1.0, 6.0]
    with pytest.raises(ValueError, match="Unknown aggregation"):
        detect.aggregate(s, "mode")
    with pytest.raises(ValueError, match="No window"):
        detect.aggregate([], "mean")


def test_result_reports_every_number(stub, wav_file):
    r = detect.analyze(wav_file(fake_speech(9.0)), "multi_window", "min")
    s = np.array(r.window_scores)
    assert r.n_windows == len(s) == len(r.window_starts) >= 3
    assert r.score == r.minimum == s.min()
    assert (r.mean, r.median, r.maximum, r.std) == pytest.approx((s.mean(), np.median(s), s.max(), s.std()))
    assert r.seconds >= 0


def test_original_method_is_one_window(stub, wav_file):
    r = detect.analyze(wav_file(fake_speech(9.0)), "original")
    assert r.n_windows == 1 and r.aggregation == "none"
    with pytest.raises(ValueError, match="Unknown method"):
        detect.analyze(wav_file(fake_speech()), "other")


def test_long_recordings_are_scored_in_batches(monkeypatch):
    import torch
    sizes = []

    def model(x):
        sizes.append(len(x))
        return None, torch.zeros(len(x), 2)
    monkeypatch.setattr(detect, "_model", lambda: model)
    assert len(detect._score_batch(np.zeros((20, N), dtype=np.float32))) == 20
    assert sizes == [8, 8, 4]


# ---------------------------------------------------------------- bad audio
def test_silent_empty_and_corrupted_files(wav_file, tmp_path):
    broken = tmp_path / "broken.flac"
    broken.write_bytes(b"\x00\x01nonsense")
    for path, message in ((wav_file(np.zeros(SR)), "No sound"), (wav_file(np.zeros(0), "e.wav"), "No sound"),
                          (broken, "Couldn't read"), (tmp_path / "missing.wav", "Couldn't read")):
        with pytest.raises(ValueError, match=message):
            load_untrimmed(path)
        assert quality_issue(path)


def test_quality_issue(wav_file):
    assert quality_issue(wav_file(fake_speech(4.0))) is None
    assert "Too little speech" in quality_issue(wav_file(fake_speech(1.0)))
    assert "distorted" in quality_issue(wav_file(np.clip(fake_speech(4.0) * 20, -1, 1)))


# ---------------------------------------------------------------- the real network
@needs_aasist
def test_spoof_score_is_the_original_single_window_score(wav_file):
    path = wav_file(fake_speech(6.0))
    expected = detect._score_batch(detect._window(load_untrimmed(path))[None])[0]
    assert detect.spoof_score(path) == pytest.approx(float(expected), abs=1e-5)
    assert isinstance(detect.spoof_score(str(path)), float)


@needs_aasist
def test_batching_does_not_change_scores():
    windows = np.stack([detect._fill(fake_speech(4.1, seed=i)) for i in range(3)]).astype(np.float32)
    single = np.concatenate([detect._score_batch(w[None]) for w in windows])
    assert np.allclose(detect._score_batch(windows), single, atol=1e-3)

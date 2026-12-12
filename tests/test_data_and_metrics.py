"""Dataset loaders, leak-free splits, metrics, and the training scripts end to end."""
import math
import sys

import numpy as np
import pytest
import soundfile as sf
from conftest import fake_speech

from pipeline import datasets, metrics, replay


# ---------------------------------------------------------------- metrics
def test_far_frr_and_boundary():
    assert metrics.far([0, 1, 2, 3], 2) == 0.5      # a score AT the threshold is let in
    assert metrics.frr([0, 1, 2, 3], 2) == 0.5
    assert math.isnan(metrics.far([], 0))


def test_auc_and_eer():
    assert metrics.roc_auc([3, 4], [1, 2]) == 1 and metrics.eer([3, 4], [1, 2])[0] == 0
    assert metrics.roc_auc([1, 2], [3, 4]) == 0
    assert metrics.roc_auc([1, 1], [1, 1]) == 0.5
    rng = np.random.default_rng(0)
    g, a = rng.normal(1, 1, 4000), rng.normal(-1, 1, 4000)
    assert metrics.eer(g, a)[0] == pytest.approx(0.1587, abs=0.015)  # known answer for these two bell curves
    from sklearn.metrics import roc_auc_score
    assert metrics.roc_auc(g, a) == pytest.approx(roc_auc_score([1] * 4000 + [0] * 4000, np.r_[g, a]))


def test_threshold_sits_in_the_middle_of_the_gap():
    assert metrics.pick_threshold([5, 6, 7], [-3, -2, -1]) == 2
    assert metrics.pick_threshold([5, 6, 7, -10], [-3, -2, -1]) == 2


def test_max_frr_threshold():
    live = np.arange(100.0)
    assert metrics.frr(live, metrics.pick_threshold(live, strategy="max_frr", max_frr=0.05)) == 0.05
    assert metrics.frr([1, 2, 3], metrics.pick_threshold([1, 2, 3], strategy="max_frr")) == 0
    with pytest.raises(ValueError):
        metrics.pick_threshold([1, 2])


def test_decision_metrics_positive_class_is_attack():
    m = metrics.decision_metrics(genuine_passed=[1, 1, 1, 0], attack_passed=[0, 0, 0, 0, 1])
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (4, 1, 3, 1)
    assert m["recall"] == m["precision"] == 0.8 and m["far"] == 0.2 and m["frr"] == 0.25
    assert m["balanced_accuracy"] == pytest.approx(0.775)


def test_wilson_interval():
    lo, hi = metrics.wilson(0, 6)
    assert lo == 0 and hi == pytest.approx(0.39, abs=0.005)


# ---------------------------------------------------------------- local and app data
def write(path, seconds=0.5, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, fake_speech(seconds, **kw), 16000)


def test_local_dataset_with_metadata(tmp_path, capsys):
    for name in ("genuine/a.wav", "replay/phone/b.wav", "other/c.wav"):
        write(tmp_path / name)
    (tmp_path / "metadata.csv").write_text(
        "file,speaker_id,playback_device,source_id\nreplay/phone/b.wav,ann,iPhone,s1\nreplay/gone.wav,x,,\n")
    r = {x.recording_id: x for x in datasets.load_local(tmp_path)}
    assert set(r) == {"genuine/a.wav", "replay/phone/b.wav"}
    b = r["replay/phone/b.wav"]
    assert (b.label, b.speaker, b.playback_device, b.group) == ("replay", "ann", "iPhone", "s1")
    assert "don't exist" in capsys.readouterr().out


def test_app_dataset_uses_the_log_for_labels(tmp_path, capsys):
    write(tmp_path / "audio" / "real" / "ann" / "2026-12-11T10-00-00_ann.wav")
    write(tmp_path / "audio" / "x" / "2026-12-11T10-00-05_ann.wav")
    write(tmp_path / "audio" / "x" / "stray.wav")
    log = tmp_path / "log.csv"
    log.write_text("time,claimed_user,attempt_type,phrase,transcript\n2026-12-11T10:00:00,ann,L1 Replay,p,t\n"
                   "2026-12-11T10:00:05,ann,Other,p,t\n2026-12-06T10:00:00,ann,Genuine,p,t\n")
    r = datasets.load_app(log, tmp_path / "audio")
    assert [(x.label, x.speaker) for x in r] == [("replay", "ann"), ("impostor", "")]
    assert "1 saved recording" in capsys.readouterr().out


def test_unknown_label():
    with pytest.raises(ValueError, match="unknown label"):
        datasets.Recording("x", "bonafide", "x")


# ---------------------------------------------------------------- ASVspoof
def make_2019(root, lines):
    proto = root / "PA" / "ASVspoof2019_PA_cm_protocols" / "ASVspoof2019.PA.cm.train.trn.txt"
    proto.parent.mkdir(parents=True)
    proto.write_text(lines)
    for i in (1, 2):
        write(root / "PA" / "ASVspoof2019_PA_train" / "flac" / f"PA_T_000000{i}.flac")


def test_asvspoof2019(tmp_path, capsys):
    make_2019(tmp_path, "PA_0079 PA_T_0000001 aaa - bonafide\nPA_0080 PA_T_0000002 aab AA spoof\n"
                        "PA_0080 PA_T_0000003 aab AA spoof\n")
    r = datasets.load_asvspoof2019_pa("train", tmp_path)
    assert [(x.label, x.speaker, x.room) for x in r] == [("genuine", "PA_0079", "aaa"), ("replay", "PA_0080", "aab")]
    assert "1 of 3" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        datasets.load_asvspoof2019_pa("train", tmp_path, missing="error")
    with pytest.raises(FileNotFoundError, match="detection.md"):
        datasets.load_asvspoof2019_pa("dev", tmp_path)


@pytest.mark.parametrize("line", ["PA_0079 PA_T_0000001 aaa -", "PA_0079 PA_T_0000001 aaa - genuine"])
def test_asvspoof2019_rejects_bad_protocols(tmp_path, line):
    make_2019(tmp_path, line + "\n")
    with pytest.raises(ValueError):
        datasets.load_asvspoof2019_pa("train", tmp_path)


def test_asvspoof2021(tmp_path):
    keys = tmp_path / "keys" / "PA" / "CM" / "trial_metadata.txt"
    keys.parent.mkdir(parents=True)
    keys.write_text("PA_0010 PA_E_1000001 R3 M3 d4 r1 m1 s4 c4 spoof notrim eval\n"
                    "PA_0011 PA_E_1000002 R1 M2 d1 - - - - bonafide notrim eval\n"
                    "PA_0011 PA_E_1000003 R1 M2 d1 - - - - bonafide notrim progress\n")
    for i in (1, 2, 3):
        write(tmp_path / "ASVspoof2021_PA_eval" / "flac" / f"PA_E_100000{i}.flac")
    r = datasets.load_asvspoof2021_pa(tmp_path)
    assert [(x.label, x.microphone) for x in r] == [("replay", "M3"), ("genuine", "M2")]
    with pytest.raises(FileNotFoundError):
        datasets.load_asvspoof2021_pa(tmp_path / "nothing")


# ---------------------------------------------------------------- splits
def recs(n, label="genuine", **kw):
    return [datasets.Recording("x", label, f"{label}{i}", **{k: v(i) for k, v in kw.items()}) for i in range(n)]


def test_folds_never_split_a_source_and_cover_everything():
    r = recs(20, source_id=lambda i: f"s{i // 4}") + recs(6, "replay", source_id=lambda i: f"r{i // 2}")
    parts = datasets.folds(r, n=3)
    assert sorted(np.concatenate(parts)) == list(range(26))
    where = {}
    for f, part in enumerate(parts):
        assert any(r[i].label == "replay" for i in part)
        for i in part:
            assert where.setdefault(r[i].group, f) == f


def test_speaker_folds():
    r = recs(6, speaker=lambda i: "ab"[i % 2])
    for part in datasets.folds(r, "speaker"):
        assert len({r[i].speaker for i in part}) == 1
    with pytest.raises(ValueError, match="no speaker"):
        datasets.folds(recs(2), "speaker")


def test_balanced_subset():
    r = datasets.balanced_subset(recs(50) + recs(5, "replay"), 10)
    assert sum(x.is_live for x in r) == 10 and len(r) == 15


# ---------------------------------------------------------------- scripts, end to end on synthetic data
def test_train_then_calibrate_on_the_asvspoof_layout(tmp_path, monkeypatch):
    from scripts import calibrate_replay, train_replay
    for part, ext, letter in (("train", "trn", "T"), ("dev", "trl", "D")):
        lines = []
        for i in range(8):
            live, name = i % 2 == 0, f"PA_{letter}_{i:07d}"
            write(tmp_path / f"ASVspoof2019_PA_{part}" / "flac" / f"{name}.flac", 2, seed=i + 100 * (part == "dev"), bass=live)
            lines.append(f"PA_{i:04d} {name} aaa {'-' if live else 'AA'} {'bonafide' if live else 'spoof'}")
        (tmp_path / f"ASVspoof2019.PA.cm.{part}.{ext}.txt").write_text("\n".join(lines))
    load = datasets.load_asvspoof2019_pa
    monkeypatch.setattr(datasets, "load_asvspoof2019_pa", lambda part: load(part, tmp_path))
    model = tmp_path / "m.npz"
    monkeypatch.setattr(sys, "argv", ["x", "--dataset", "asvspoof2019", "--components", "2", "--output", str(model)])
    train_replay.main()
    fresh = replay.ReplayModel.load(model)
    assert fresh.threshold is None and fresh.gmm_cfg.pitch_shifts == () and fresh.metadata["n_replay"] == 4
    monkeypatch.setattr(sys, "argv", ["x", "--dataset", "asvspoof2019", "--model", str(model)])
    calibrate_replay.main()
    done = replay.ReplayModel.load(model)
    assert done.threshold is not None
    assert done.metadata["calibration"]["method"] == "recordings the model never saw"

"""Challenges, the access decision, the log, and the whole login with stubbed models."""
import csv
import re

import numpy as np
import pytest
from conftest import fake_speech

from pipeline import attempt_log, liveness
from pipeline.challenge import ChallengeError, ChallengeStore
from pipeline.decision import REQUIRED, Check, decide, passes


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- challenges
def test_challenge_works_once(clock):
    store = ChallengeStore(60, False, clock)
    c = store.issue("a")
    assert store.consume(c.token, "a").phrases == c.phrases
    with pytest.raises(ChallengeError, match="already used"):
        store.consume(c.token, "a")


def test_challenge_expires(clock):
    store = ChallengeStore(60, False, clock)
    on_time, late = store.issue("a"), store.issue("b")
    clock.now = 60
    store.consume(on_time.token, "a")
    clock.now = 60.1
    with pytest.raises(ChallengeError, match="expired"):
        store.consume(late.token, "b")


def test_challenge_belongs_to_one_session(clock):
    store = ChallengeStore(60, False, clock)
    c = store.issue("a")
    for token, session in ((c.token, "b"), ("made-up", "a"), ("", "a")):
        with pytest.raises(ChallengeError, match="no longer valid"):
            store.consume(token, session)
    store.consume(c.token, "a")  # the failed tries didn't use it up


def test_new_challenge_cancels_the_old_one(clock):
    store = ChallengeStore(60, False, clock)
    old, new = store.issue("a"), store.issue("a")
    with pytest.raises(ChallengeError):
        store.consume(old.token, "a")
    store.consume(new.token, "a")


def test_two_stage_challenge_must_be_revealed(clock):
    store = ChallengeStore(60, True, clock)
    c = store.issue("a")
    assert len(set(c.phrases)) == 2 and c.revealed == 1
    with pytest.raises(ChallengeError, match="second sentence"):
        store.consume(c.token, "a")
    c = store.issue("a")
    assert store.reveal_next(c.token, "someone else") is None
    assert store.reveal_next(c.token, "a").revealed == 2
    assert len(store.consume(c.token, "a").phrases) == 2
    assert store.reveal_next(c.token, "a") is None


def test_old_challenges_are_forgotten(clock):
    store = ChallengeStore(1, False, clock)
    for i in range(50):
        store.issue(f"s{i}")
    clock.now = 100
    store.issue("last")
    assert len(store._items) == 1


def test_matching_two_sentences():
    a = "The purple tiger carried seven lemons in the kitchen."
    b = "The lazy rabbit counted three bottles in the museum."
    assert liveness.match_all((a,), a) == liveness.match(a, a) == 1
    assert liveness.match_all((a, b), f"{a} {b}") == 1
    assert liveness.match_all((a, b), a) < 0.5
    assert liveness.match_all((a, b), f"{b} {a}") < 0.5
    assert liveness.match_all((a,), "") == 0


# ---------------------------------------------------------------- decision
def checks(**status):
    return [Check(k, status.get(k, "pass")) for k in REQUIRED]


def test_all_four_must_pass():
    assert decide(checks()).granted
    for key in REQUIRED:
        for bad in ("fail", "unavailable", "error"):
            d = decide(checks(**{key: bad}))
            assert not d.granted and d.title == "Access denied" and len(d.reasons) == 1


def test_missing_check_is_refused():
    assert not decide(checks()[:3]).granted
    assert not decide([]).granted
    with pytest.raises(ValueError):
        decide(checks() + [Check("replay", "pass")])


def test_all_reasons_are_listed():
    d = decide(checks(phrase="fail", speaker="fail", deepfake="fail", replay="fail"))
    assert d.reasons == ("Incorrect phrase", "Speaker mismatch", "Suspected AI-generated speech",
                         "Suspected audio playback")


def test_experimental_mode_never_says_granted():
    for c, outcome in ((checks(), "ACCEPT"), (checks(replay="unavailable"), "INCOMPLETE"),
                       (checks(speaker="fail"), "REJECT")):
        d = decide(c, experimental=True)
        assert d.outcome == outcome and d.title.startswith("Experiment") and "granted" not in d.title.lower()


def test_threshold_boundary():
    assert passes(0.45, 0.45) and not passes(np.nextafter(0.45, 0), 0.45)
    assert not passes(float("nan"), -100)


# ---------------------------------------------------------------- log
OLD_ROW = "2026-12-06T20:00:00,ann,Genuine,The phrase.,The phrase.,pass,-3.2,0.71,ACCEPT"


def test_old_log_is_upgraded_without_losing_anything(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(",".join(attempt_log.ORIGINAL) + "\n" + OLD_ROW + "\n", encoding="utf-8")
    attempt_log.append(path, {"time": "t", "claimed_user": "bob", "decision": "REJECT", "replay_score": -4.0})
    rows = read(path)
    assert [rows[0][c] for c in attempt_log.ORIGINAL] == OLD_ROW.split(",") and rows[0]["replay_score"] == ""
    assert rows[1]["replay_score"] == "-4.0" and len(rows) == 2
    assert list(rows[0])[:9] == attempt_log.ORIGINAL


def test_log_rejects_surprises(tmp_path):
    with pytest.raises(ValueError):
        attempt_log.append(tmp_path / "log.csv", {"nonsense": 1})
    path = tmp_path / "other.csv"
    path.write_text("time,extra\n1,2\n")
    with pytest.raises(ValueError, match="unexpected columns"):
        attempt_log.append(path, {"time": "t"})
    assert path.read_text() == "time,extra\n1,2\n"


# ---------------------------------------------------------------- the whole login
@pytest.fixture
def app(tmp_path, monkeypatch, installed_model):
    """The real app code. Whisper, ECAPA and AASIST are stubbed, the replay model is the
    synthetic one, and every file it writes goes to a temporary folder."""
    import app as module
    from pipeline.detect import SpoofResult

    fake = {"speaker": 0.8, "deepfake": 2.0, "heard": ""}

    def spoof(path):
        s = fake["deepfake"]
        return SpoofResult(s, "original", "none", (s,), (0.0,), s, s, s, s, 0.0, 1, 0.01)
    monkeypatch.setattr(module, "LOG_FILE", tmp_path / "log.csv")
    monkeypatch.setattr(module, "ATTEMPT_AUDIO_DIR", tmp_path / "audio")
    monkeypatch.setattr(module, "EXPERIMENTAL", False)
    monkeypatch.setattr(module, "enrolled_users", lambda: ["ann"])
    monkeypatch.setattr(module, "load_voiceprint", lambda u: None)
    monkeypatch.setattr(module.verify, "embed", lambda w: None)
    monkeypatch.setattr(module.verify, "similarity", lambda a, b: fake["speaker"])
    monkeypatch.setattr(module.detect, "analyze", spoof)
    monkeypatch.setattr(module.liveness, "transcribe", lambda p: fake["heard"])

    class Harness:
        pass
    h = Harness()
    h.module, h.fake = module, fake
    h.rows = lambda: read(tmp_path / "log.csv") if (tmp_path / "log.csv").exists() else []

    def submit(path, token):
        return re.sub(r"<[^>]+>", " ", module.do_login("ann", str(path), token, "Genuine")[0])

    def login(path, heard=None, **values):
        c = module.CHALLENGES.issue("")
        fake.update({"heard": c.phrases[0] if heard is None else heard, **values})
        return submit(path, c.token)
    h.submit, h.login = submit, login
    return h


def test_login_accepts_when_everything_passes(app, wav_file):
    text = app.login(wav_file(fake_speech(4.0)))
    assert "Access granted" in text and text.count("Passed") == 4
    row = app.rows()[0]
    assert row["decision"] == "ACCEPT" and row["replay_decision"] == "pass" and row["mode"] == "normal"
    assert float(row["total_seconds"]) > 0 and row["aasist_windows"] == "2.0000"


def test_login_names_every_failed_check(app, wav_file):
    text = app.login(wav_file(fake_speech(4.0, bass=False)), heard="something else", speaker=0.1, deepfake=-9.0)
    for reason in ("Access denied", "Incorrect phrase", "Speaker mismatch", "Suspected AI-generated speech",
                   "Suspected audio playback"):
        assert reason in text
    assert app.rows()[0]["decision"] == "REJECT"


def test_login_is_refused_without_a_replay_model(app, wav_file, installed_model):
    installed_model.unlink()
    text = app.login(wav_file(fake_speech(4.0)))
    assert "Access denied" in text and "Replay detection unavailable" in text
    assert app.rows()[0]["replay_decision"] == "unavailable"


def test_login_is_refused_when_a_check_crashes(app, wav_file, monkeypatch):
    def boom(path):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(app.module.detect, "analyze", boom)
    text = app.login(wav_file(fake_speech(4.0)))
    assert "Access denied" in text and "Deepfake detection unavailable" in text
    assert app.rows()[0]["spoof_score"] == ""


def test_reused_challenge_is_not_judged(app, wav_file):
    path = wav_file(fake_speech(4.0))
    c = app.module.CHALLENGES.issue("")
    app.fake["heard"] = c.phrases[0]
    assert "Access granted" in app.submit(path, c.token)
    again = app.submit(path, c.token)
    assert "Try again" in again and "already used" in again and len(app.rows()) == 1


def test_poor_audio_asks_for_a_retry(app, wav_file):
    text = app.login(wav_file(np.zeros(32000)))
    assert "Try again" in text and "Insufficient audio quality" in text and app.rows() == []


def test_experimental_login_is_labeled(app, wav_file, monkeypatch, installed_model):
    monkeypatch.setattr(app.module, "EXPERIMENTAL", True)
    installed_model.unlink()
    text = app.login(wav_file(fake_speech(4.0)))
    assert "Experiment: incomplete" in text and "granted" not in text.lower() and "Verified as" not in text
    assert (app.rows()[0]["decision"], app.rows()[0]["mode"]) == ("INCOMPLETE", "experimental")


def test_login_takes_the_microphone_and_uploads(app):
    assert app.module.UPLOADS and app.module.attempt.sources == ["microphone", "upload"]
    assert app.module.audio_input("x", upload=False).sources == ["microphone"]


def test_near_miss_shows_why_it_failed(app):
    card = app.module.card(Check("speaker", "fail", 0.448, 0.45))
    assert "0.448" in card and "0.450" in card

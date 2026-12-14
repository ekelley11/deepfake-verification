"""VoiceGate: deepfake-resistant voice login prototype.

Run from the repo root:
    .venv\\Scripts\\python app.py
then open http://127.0.0.1:7860

Login = phrase match (Whisper) + speaker verification (ECAPA-TDNN) + deepfake detection
(wav2vec 2.0) + replay detection (LFCC-GMM). Access only if all four pass.

You can record live or upload a file. Options:
    --mic-only       no uploads at login, as a real deployment should be
    --experimental   for use before the replay detector is trained. It never grants access; it
                     only shows what the checks would say.
"""
import html
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import gradio as gr

from pipeline import attempt_log, config, detect, liveness, replay, verify
from pipeline.audio import quality_issue
from pipeline.challenge import Challenge, ChallengeError, ChallengeStore
from pipeline.config import (
    ATTEMPT_AUDIO_DIR, LIVENESS_THRESHOLD, LOG_FILE, SAMPLE_RATE, SPOOF_THRESHOLD, VERIFY_THRESHOLD,
)
from pipeline.decision import REQUIRED, TITLES, Check, decide, passes
from pipeline.enroll import clean_name, enroll, enrolled_users, load_voiceprint
from preprocessing.preprocess import preprocess

PAPER, INK, BLUE = "#f7f6f1", "#1a1a19", "#2f2be0"
# "L2 AI clone" = the clone's file was uploaded; "(played)" = it came out of a loudspeaker.
ATTEMPT_TYPES = ["Genuine", "Impostor", "L1 Replay", "L2 AI clone", "L2 AI clone (played)"]
MIN_SECONDS = config.MIN_SPEECH_SECONDS
EXPERIMENTAL = config.EXPERIMENTAL_MODE or "--experimental" in sys.argv
UPLOADS = config.ALLOW_UPLOADS and "--mic-only" not in sys.argv
CHALLENGES = ChallengeStore()

# Every login attempt's audio is kept locally (gitignored: biometric data) so thresholds
# can be calibrated, and the replay detector trained, on real app recordings:
#   .venv\Scripts\python scripts/train_replay.py --dataset app
AUDIO_FOLDER = {
    "Genuine": "real/{user}",
    "Impostor": "real/impostor",
    "L1 Replay": "attacks/l1_replay",
    "L2 AI clone": "attacks/l2_clone",
    "L2 AI clone (played)": "attacks/l2_clone_played",
}


# ---------------------------------------------------------------- helpers
def load_clip(path: str):
    wav = preprocess(Path(path))
    if len(wav) < MIN_SECONDS * SAMPLE_RATE:
        raise ValueError(f"Clip is too short after trimming silence (need {MIN_SECONDS}+ s of speech).")
    return wav


def users_dropdown(value=None):
    users = enrolled_users()
    return gr.Dropdown(choices=users, value=value if value in users else (users[0] if users else None))


def users_html() -> str:
    users = enrolled_users()
    if not users:
        return "<div class='vg-empty'>No one enrolled yet.</div>"
    chips = "".join(f"<span class='vg-chip'>{html.escape(u)}</span>" for u in users)
    return f"<div class='vg-chips'>{chips}</div>"


def phrase_html(challenge: Challenge) -> str:
    shown = challenge.phrases[: challenge.revealed]
    phrases = "".join(f"<div class='vg-phrase'>“{html.escape(p)}”</div>" for p in shown)
    if len(shown) > 1:
        kicker, hint = "Now say this one too", "Keep recording. Read the second sentence, then stop."
        phrases = f"<div class='vg-phrase vg-done'>“{html.escape(shown[0])}”</div><div class='vg-phrase'>“{html.escape(shown[1])}”</div>"
    else:
        kicker = "Say this phrase"
        hint = "Press record, wait one second, then read it out loud."
        hint += (" A second sentence appears while you record." if len(challenge.phrases) > 1
                 else " Each sentence works once, so old recordings can't be reused.")
    left = max(0.0, CHALLENGES.lifetime - (CHALLENGES._clock() - challenge.issued_at))
    timer = (f"<div class='vg-timer'><div style='animation-duration:{CHALLENGES.lifetime:g}s;"
             f"animation-delay:-{CHALLENGES.lifetime - left:.1f}s'></div></div>"
             f"<div class='vg-hint'>{hint} It expires after {CHALLENGES.lifetime:g} seconds.</div>")
    return f"<div class='vg-challenge'><div class='vg-kicker'>{kicker}</div>{phrases}{timer}</div>"


def notice(kind: str, title: str, body: str = "") -> str:
    return f"<div class='vg-notice {kind}'><b>{html.escape(title)}</b>{'<br>' + body if body else ''}</div>"


def bar(score: float, lo: float, hi: float, threshold: float, ok: bool) -> str:
    pos = lambda v: max(0.0, min(100.0, (v - lo) / (hi - lo) * 100))
    return (
        f"<div class='vg-bar'><div class='vg-fill {'ok' if ok else 'bad'}' style='width:{pos(score):.1f}%'></div>"
        f"<div class='vg-mark' style='left:{pos(threshold):.1f}%' title='threshold'></div></div>"
    )


def check_card(title: str, status: str, value: str, detail: str, meter: str = "") -> str:
    label = {"pass": "Passed", "fail": "Failed", "unavailable": "Not available", "error": "Error"}[status]
    return (
        f"<div class='vg-card'><div class='vg-card-top'><span class='vg-card-title'>{title}</span>"
        f"<span class='vg-pill {'pending' if status in ('unavailable', 'error') else status}'>{label}</span></div>"
        f"<div class='vg-score'>{value}</div>{meter}<div class='vg-detail'>{detail}</div></div>"
    )


def save_attempt_audio(audio: str, user: str, attempt_type: str, stamp: str) -> None:
    folder = ATTEMPT_AUDIO_DIR / AUDIO_FOLDER.get(attempt_type, "other").format(user=user)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(audio, folder / f"{stamp.replace(':', '-')}_{user}{Path(audio).suffix}")


# ---------------------------------------------------------------- actions
def do_enroll(name, c1, c2, c3):
    key = clean_name(name or "")
    if not key:
        return notice("warn", "Enter a name first."), users_html(), users_dropdown()
    clips = [c for c in (c1, c2, c3) if c]
    if len(clips) < 3:
        return notice("warn", "Record or upload all 3 clips."), users_html(), users_dropdown()
    try:
        wavs = [load_clip(c) for c in clips]
    except Exception as e:  # unreadable format, too short, ...
        return notice("bad", "Couldn't read a clip.", html.escape(str(e))), users_html(), users_dropdown()

    existed = key in enrolled_users()
    consistency = enroll(key, wavs)
    tip = (
        "Clips are consistent."
        if consistency >= 0.5
        else "Clips don't match each other well. Re-record somewhere quieter for a stronger voiceprint."
    )
    title = f"Voiceprint {'updated' if existed else 'saved'} for {key}"
    body = f"Clip consistency: <b>{consistency:.2f}</b>. {tip}"
    return notice("good" if consistency >= 0.5 else "warn", title, body), users_html(), users_dropdown(key)


def session_of(request: gr.Request | None) -> str:
    return getattr(request, "session_hash", None) or ""


def new_challenge(request: gr.Request = None):
    c = CHALLENGES.issue(session_of(request))
    return c.token, phrase_html(c)


def reveal_second(token, request: gr.Request = None):
    """Two-stage mode: show the second sentence a few seconds after recording starts."""
    time.sleep(config.SECOND_STAGE_DELAY)
    c = CHALLENGES.reveal_next(token, session_of(request))
    return phrase_html(c) if c else gr.skip()


def run_check(key: str, fn) -> Check:
    """Run one check. If it crashes, the result is an error, which counts as a refusal."""
    started = time.perf_counter()
    try:
        check = fn()
    except Exception as e:
        print(f"{TITLES[key]} failed: {type(e).__name__}: {e}")
        return Check(key, "error", seconds=time.perf_counter() - started, detail="This check crashed. See the terminal.")
    return Check(check.key, check.status, check.score, check.threshold,
                 check.seconds or time.perf_counter() - started, check.detail)


def run_checks(audio: str, user: str, phrases) -> tuple[dict[str, Check], str, detect.SpoofResult | None]:
    """The four independent checks, plus what Whisper heard and the deepfake detector's details."""
    heard, spoof = "", None

    def phrase():
        nonlocal heard
        heard = liveness.transcribe(audio)
        score = liveness.match_all(phrases, heard)
        return Check("phrase", "pass" if passes(score, LIVENESS_THRESHOLD) else "fail", score, LIVENESS_THRESHOLD,
                     detail=f"Heard: “{heard}”")

    def speaker():
        score = verify.similarity(verify.embed(load_clip(audio)), load_voiceprint(user))
        return Check("speaker", "pass" if passes(score, VERIFY_THRESHOLD) else "fail", score, VERIFY_THRESHOLD,
                     detail=f"ECAPA-TDNN similarity to {user}")

    def deepfake():
        nonlocal spoof
        spoof = detect.analyze(audio)  # the original file: it was trained on untrimmed audio
        parts = f", {spoof.aggregation} of {spoof.n_windows} parts" if spoof.n_windows > 1 else ""
        return Check("deepfake", "pass" if passes(spoof.score, SPOOF_THRESHOLD) else "fail", spoof.score,
                     SPOOF_THRESHOLD, spoof.seconds, f"{detect.NAMES[spoof.method]} real-speech score{parts}")

    def replayed():
        r = replay.check_replay(audio)
        return Check("replay", r.status, r.score, r.threshold, r.seconds, r.detail or "LFCC-GMM live-vs-replay score")

    checks = {k: run_check(k, f) for k, f in
              (("phrase", phrase), ("speaker", speaker), ("deepfake", deepfake), ("replay", replayed))}
    return checks, heard, spoof


METERS = {"phrase": (0, 1), "speaker": (0, 1), "deepfake": (-12, 12), "replay": (-15, 15)}


def card(check: Check) -> str:
    signed = check.key in ("deepfake", "replay")
    # An extra digit when the score is so close that "0.45, threshold 0.45, failed" would show.
    close = None not in (check.score, check.threshold) and abs(check.score - check.threshold) < 0.01
    num = lambda v: "–" if v is None else f"{v:{'+' if signed else ''}.{3 if close else 2}f}"
    parts = [html.escape(check.detail)]
    if check.threshold is not None:
        parts.append(f"threshold {num(check.threshold)}")
    parts.append(f"{check.seconds:.2f} s")
    meter = bar(check.score, *METERS[check.key], check.threshold, check.status == "pass") if check.score is not None else ""
    return check_card(TITLES[check.key], check.status, num(check.score), " · ".join(parts), meter)


def retry(message: str, request) -> tuple:
    """Not a verdict: nothing was judged, so nothing is logged. A new sentence is issued."""
    return (notice("warn", "Try again", html.escape(message)), *new_challenge(request), None)


def do_login(user, audio, token, attempt_type, request: gr.Request = None):
    if not user:
        return notice("warn", "Pick an enrolled user first."), gr.skip(), gr.skip(), gr.skip()
    if user not in enrolled_users():
        return notice("warn", "That person isn't enrolled."), gr.skip(), gr.skip(), gr.skip()
    if not audio:
        return notice("warn", "Record or upload your attempt first." if UPLOADS else "Record your attempt first."), gr.skip(), gr.skip(), gr.skip()
    started = time.perf_counter()
    try:
        challenge = CHALLENGES.consume(token, session_of(request))
    except ChallengeError as e:
        return retry(str(e), request)
    problem = quality_issue(audio)
    if problem:
        return retry(f"Insufficient audio quality: {problem}", request)

    checks, heard, spoof = run_checks(audio, user, challenge.phrases)
    result = decide(list(checks.values()), EXPERIMENTAL)
    total = time.perf_counter() - started

    if result.reasons:
        sub = ". ".join(html.escape(r) for r in result.reasons) + "."
    else:
        sub = "All four checks passed." if EXPERIMENTAL else f"Verified as <b>{html.escape(user)}</b>."
    if EXPERIMENTAL:
        sub += " <span class='vg-muted'>This is a test result, not a login.</span>"
    look = "experiment" if EXPERIMENTAL else "accept" if result.granted else "reject"
    decision = (f"<div class='vg-decision {look}'><div class='vg-decision-title'>{result.title}</div>"
                f"<div class='vg-decision-sub'>{sub}</div></div>")

    stamp = datetime.now().isoformat(timespec="seconds")
    save_attempt_audio(audio, user, attempt_type, stamp)
    value = lambda x, digits=4: "" if x is None else round(x, digits)
    c = checks
    attempt_log.append(LOG_FILE, {
        "time": stamp, "claimed_user": user, "attempt_type": attempt_type,
        "phrase": " ".join(challenge.phrases), "transcript": heard, "liveness": c["phrase"].status,
        "spoof_score": value(c["deepfake"].score), "verify_score": value(c["speaker"].score),
        "decision": result.outcome, "phrase_score": value(c["phrase"].score),
        "replay_score": value(c["replay"].score), "replay_threshold": value(c["replay"].threshold),
        "replay_decision": c["replay"].status, "spoof_threshold": SPOOF_THRESHOLD, "verify_threshold": VERIFY_THRESHOLD,
        "aasist_windows": " ".join(f"{x:.4f}" for x in spoof.window_scores) if spoof else "",
        "aasist_config": f"{spoof.method}/{spoof.aggregation}" if spoof else "",
        **{f"{k}_seconds": round(c[k].seconds, 3) for k in REQUIRED},
        "total_seconds": round(total, 3), "mode": "experimental" if EXPERIMENTAL else "normal",
        "reasons": "; ".join(result.reasons),
    })
    cards = "".join(card(checks[k]) for k in REQUIRED)
    return (decision + f"<div class='vg-checks'>{cards}</div>", *new_challenge(request), None)


# ---------------------------------------------------------------- styling
# Editorial lab look: off-white paper, near-black ink, Besley headlines, Inter text,
# black pill buttons, and a blue-to-yellow line-art waveform as the one splash of color.
gray = gr.themes.Color(
    c50="#fafaf7", c100="#f4f3ee", c200="#e8e6df", c300="#d6d4cb", c400="#b3b1a8", c500="#8c8a82",
    c600="#6b6963", c700="#4f4e49", c800="#34332f", c900="#1f1f1d", c950="#121211", name="paper",
)
theme = gr.themes.Base(
    primary_hue=gray, neutral_hue=gray,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill=PAPER,
    body_text_color=INK,
    body_text_color_subdued="#5f5e58",
    background_fill_primary="#ffffff",
    background_fill_secondary="#f4f3ee",
    block_background_fill="#ffffff",
    block_border_color="#e4e2da",
    block_border_width="1px",
    block_radius="18px",
    block_shadow="none",
    block_label_background_fill="#f4f3ee",
    block_label_text_color="#4f4e49",
    block_title_text_color=INK,
    input_background_fill="#fafaf7",
    input_border_color="#e4e2da",
    input_border_color_focus=INK,
    input_placeholder_color="#8c8a82",
    border_color_primary="#e4e2da",
    border_color_accent=INK,
    button_large_radius="999px",
    button_small_radius="999px",
    button_primary_background_fill=INK,
    button_primary_background_fill_hover="#3a3936",
    button_primary_text_color="#ffffff",
    button_primary_border_color=INK,
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f4f3ee",
    button_secondary_text_color=INK,
    button_secondary_border_color="#d6d4cb",
    checkbox_background_color_selected=INK,
    checkbox_border_color_selected=INK,
    checkbox_label_background_fill_selected="#f4f3ee",
    color_accent=INK,
    color_accent_soft="#f4f3ee",
    loader_color=BLUE,
)

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Besley:ital,wght@0,400;0,500;1,400&display=swap');
:root {{ --paper:{PAPER}; --ink:{INK}; --blue:{BLUE}; --muted:#5f5e58; --line:#e4e2da; --red:#c2410c;
  --serif:"Besley", Georgia, serif; --ease:cubic-bezier(.16,1,.3,1); }}
.gradio-container {{ max-width: 1140px !important; margin: 0 auto !important; padding: 24px 32px 56px !important; color: var(--ink); caret-color: var(--blue); }}
footer {{ display: none !important; }}
::selection {{ background: rgba(47,43,224,0.18); }}
.gradio-container :focus-visible {{ outline: 2px solid var(--blue) !important; outline-offset: 2px; }}
.gradio-container button {{ transition: background-color .2s var(--ease), border-color .2s var(--ease); }}

/* header */
.vg-nav {{ display: flex; align-items: center; gap: 10px; font-weight: 500; font-size: 17px; letter-spacing: -0.01em; }}
.vg-badge {{ margin-left: auto; font-size: 13px; font-weight: 500; color: var(--ink); border: 1px solid #d6d4cb;
  background: #fff; padding: 6px 14px; border-radius: 999px; }}
.vg-hero {{ margin: 36px 0 4px; }}
.vg-art {{ width: 100%; height: 96px; display: block; }}

/* tabs */
.vg-tabs {{ margin-top: 36px !important; }}
.vg-tabs button[role="tab"] {{ font-weight: 500 !important; font-size: 16px !important; color: var(--muted) !important; }}
.vg-tabs button[role="tab"][aria-selected="true"], .vg-tabs button.selected {{ color: var(--ink) !important; }}
.vg-tabs button.selected::after, .vg-tabs button[aria-selected="true"]::after {{ background: var(--ink) !important; }}

.vg-section-title {{ font-family: var(--serif); font-weight: 400; font-size: 30px; line-height: 1.1;
  letter-spacing: -0.025em; color: var(--ink); margin: 12px 0 8px; }}
.vg-help {{ color: var(--muted); font-size: 15px; line-height: 1.6; margin: 0; max-width: 60ch; }}

/* challenge */
.vg-challenge {{ background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 22px 24px; }}
.vg-kicker {{ display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }}
.vg-kicker::before {{ content: ""; width: 22px; height: 1px; background: #b3b1a8; }}
.vg-phrase {{ font-family: var(--serif); font-size: clamp(30px, 3.4vw, 42px); line-height: 1.1; letter-spacing: -0.03em;
  color: var(--ink); margin: 12px 0 10px; }}
.vg-phrase.vg-done {{ color: #a3a198; font-size: 20px; }}
.vg-timer {{ height: 3px; background: #efeee8; border-radius: 999px; overflow: hidden; margin: 16px 0 12px; }}
.vg-timer div {{ height: 100%; background: var(--ink); transform-origin: left; animation: vg-timer linear forwards; }}
.vg-hint {{ font-size: 14px; line-height: 1.55; color: var(--muted); }}

.vg-chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.vg-chip {{ background: #fff; color: var(--ink); border: 1px solid #d6d4cb; border-radius: 999px; padding: 6px 14px; font-size: 14px; font-weight: 500; }}
.vg-empty {{ color: var(--muted); font-size: 15px; }}
.vg-placeholder {{ color: var(--muted); font-size: 15px; line-height: 1.6; border: 1px dashed #c9c7be; border-radius: 20px;
  padding: 44px 24px; text-align: center; background: transparent; }}
.vg-placeholder b {{ color: var(--ink); font-weight: 500; }}

.vg-notice {{ border-radius: 16px; padding: 14px 16px; font-size: 14px; line-height: 1.55; border: 1px solid; }}
.vg-notice.good {{ background: #fff; border-color: #d6d4cb; color: var(--ink); }}
.vg-notice.warn {{ background: #fdf6e3; border-color: #ecd9a4; color: #6a4b0c; }}
.vg-notice.bad  {{ background: #fcefe9; border-color: #f0c4b2; color: #8a2c0d; }}

/* decision */
.vg-decision {{ border-radius: 20px; padding: 22px 24px; margin-bottom: 12px; animation: vg-in .55s var(--ease) both; }}
.vg-decision.accept {{ background: var(--ink); }}
.vg-decision.accept, .vg-decision.accept * {{ color: #fff !important; }}
.vg-decision.accept::after {{ content: ""; display: block; height: 4px; border-radius: 999px; margin-top: 18px;
  background: linear-gradient(90deg, #2f2be0, #7b3fe4 30%, #d63ea6 55%, #f07b3f 78%, #f5c84b); }}
.vg-decision.reject {{ background: #fcefe9; border: 1px solid #f0c4b2; }}
.vg-decision.reject, .vg-decision.reject * {{ color: #8a2c0d !important; }}
.vg-decision.experiment {{ background: #fdf6e3; border: 1px solid #ecd9a4; }}
.vg-decision.experiment, .vg-decision.experiment * {{ color: #6a4b0c !important; }}
.vg-decision-title {{ font-family: var(--serif); font-size: clamp(30px, 3.2vw, 40px); line-height: 1.05; letter-spacing: -0.03em; }}
.vg-decision-sub {{ font-size: 15px; line-height: 1.5; margin-top: 8px; }}
.vg-muted {{ opacity: 0.8; }}
.vg-secondary {{ border: 1px solid #d6d4cb !important; color: var(--ink) !important; background: #fff !important; }}
.vg-secondary:hover {{ background: #f4f3ee !important; }}

/* checks */
.vg-checks {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
@media (max-width: 560px) {{ .vg-checks {{ grid-template-columns: 1fr; }} }}
.vg-card {{ background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 16px 18px; }}
.vg-card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.vg-card-title {{ font-size: 14px; font-weight: 500; color: var(--ink); }}
.vg-pill {{ font-size: 12px; font-weight: 500; padding: 4px 11px; border-radius: 999px; border: 1px solid; }}
.vg-pill.pass {{ color: var(--ink); border-color: #d6d4cb; background: #f4f3ee; }}
.vg-pill.fail {{ color: #8a2c0d; border-color: #f0c4b2; background: #fcefe9; }}
.vg-pill.pending {{ color: #6a4b0c; border-color: #ecd9a4; background: #fdf6e3; }}
.vg-score {{ font-family: var(--serif); font-size: 34px; letter-spacing: -0.02em; color: var(--ink); margin: 6px 0 10px;
  font-variant-numeric: tabular-nums lining-nums; }}
.vg-detail {{ font-size: 12.5px; color: var(--muted); margin-top: 10px; line-height: 1.45; }}
.vg-bar {{ position: relative; height: 8px; background: #efeee8; border-radius: 999px; }}
.vg-fill {{ height: 100%; border-radius: 999px; transform-origin: left; animation: vg-fill .9s var(--ease) both; }}
.vg-fill.ok {{ background: linear-gradient(90deg, #2f2be0, #7b3fe4 45%, #d63ea6); }}
.vg-fill.bad {{ background: var(--red); }}
.vg-mark {{ position: absolute; top: -5px; width: 2px; height: 18px; background: var(--ink); border-radius: 2px; transform: translateX(-1px); }}

@keyframes vg-timer {{ from {{ transform: scaleX(1); }} to {{ transform: scaleX(0); }} }}
@keyframes vg-in {{ from {{ transform: translateY(8px); clip-path: inset(0 0 18% 0 round 20px); }} }}
@keyframes vg-fill {{ from {{ transform: scaleX(0.03); }} }}
@media (prefers-reduced-motion: reduce) {{ .vg-decision, .vg-fill {{ animation: none; }} }}
@media (max-width: 760px) {{
  .gradio-container {{ padding: 16px 14px 40px !important; }}
  .vg-hero {{ margin-top: 24px; }}
  .vg-art {{ height: 80px; }}
}}
"""

# Gradio follows the OS dark mode by default; keep the brand look consistent.
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

# Browsers record with noise suppression, echo cancellation and auto-gain ON by default.
# Those filters reshape the voice and leave processing artifacts that the deepfake check can read as
# "synthetic", so ask for the raw microphone signal instead (enrollment and login alike).
RAW_MIC = """
<script>
(() => {
  const md = navigator.mediaDevices;
  if (!md || !md.getUserMedia || md.__vgRawMic) return;
  const original = md.getUserMedia.bind(md);
  const raw = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
  md.getUserMedia = (c = {}) => {
    if (c && c.audio) c = { ...c, audio: { ...(c.audio === true ? {} : c.audio), ...raw } };
    return original(c);
  };
  md.__vgRawMic = true;
})();
</script>
"""

def _waveform_art(n: int = 64) -> str:
    """Thin vertical bars shaped like a voice envelope, in a blue-to-yellow gradient."""
    import math
    bars = []
    for i in range(n):
        t = i / (n - 1)
        h = 0.18 + 0.82 * abs(math.sin(t * math.pi * 2.6 + 0.4)) * (0.55 + 0.45 * math.sin(t * math.pi))
        bh = 100 * h
        bars.append(f'<rect x="{i * 10 + 3}" y="{(100 - bh) / 2:.1f}" width="3.2" height="{bh:.1f}" rx="1.6"/>')
    return (f'<svg class="vg-art" viewBox="0 0 {n * 10} 100" preserveAspectRatio="none" aria-hidden="true">'
            f'<defs><linearGradient id="vgg" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{n * 10}" y2="0"><stop offset="0" stop-color="#1f1f1d"/>'
            '<stop offset=".18" stop-color="#2f2be0"/><stop offset=".42" stop-color="#7b3fe4"/>'
            '<stop offset=".62" stop-color="#d63ea6"/><stop offset=".82" stop-color="#f07b3f"/>'
            '<stop offset="1" stop-color="#f5c84b"/></linearGradient></defs>'
            f'<g fill="url(#vgg)">{"".join(bars)}</g></svg>')


LOGO = f"""<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{INK}" stroke-width="1.8"
 stroke-linecap="round" aria-hidden="true"><path d="M3 9v6M6.5 6v12M10 3v18M13.5 7v10M17 5v14M20.5 10v4"/></svg>"""

HEADER = f"""
<div class="vg-nav">{LOGO}<span>VoiceGate</span><span class="vg-badge">{"Experimental mode" if EXPERIMENTAL else "Prototype"}</span></div>
<div class="vg-hero">
  {_waveform_art()}
</div>
"""

WAVE = gr.WaveformOptions(waveform_color="#c9c7be", waveform_progress_color=INK)


def audio_input(label: str, upload: bool = True) -> gr.Audio:
    return gr.Audio(sources=["microphone", "upload"] if upload else ["microphone"], type="filepath", label=label,
                    waveform_options=WAVE, show_download_button=False)


# ---------------------------------------------------------------- layout
with gr.Blocks(theme=theme, css=CSS, js=FORCE_LIGHT, head=RAW_MIC, title="VoiceGate") as demo:
    gr.HTML(HEADER)
    if EXPERIMENTAL:
        gr.HTML(notice("warn", "Experimental mode: for testing only",
                       "Checks may be missing, so nothing here is a real login. "
                       "Start the app without <code>--experimental</code> for normal use."))
    token_state = gr.State("")

    with gr.Tabs(elem_classes="vg-tabs"):
        with gr.Tab("Enroll"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    gr.HTML("<div class='vg-section-title'>Create a voiceprint</div>"
                            "<p class='vg-help'>Record three clips of 5–8 seconds each, reading a full sentence. "
                            "Use a quiet room and the same laptop mic you'll log in with.</p>")
                    name = gr.Textbox(label="Name", placeholder="e.g. lukas", max_lines=1)
                    with gr.Row():
                        clip1, clip2, clip3 = audio_input("Clip 1"), audio_input("Clip 2"), audio_input("Clip 3")
                    enroll_btn = gr.Button("Create voiceprint", variant="primary", size="lg")
                    enroll_out = gr.HTML()
                with gr.Column(scale=1, min_width=240):
                    gr.HTML("<div class='vg-section-title'>Enrolled users</div>")
                    users_box = gr.HTML(users_html())

        with gr.Tab("Log in"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=320):
                    user = gr.Dropdown(label="Log in as", choices=enrolled_users(), interactive=True)
                    challenge = gr.HTML()
                    new_btn = gr.Button("New phrase", variant="secondary", size="sm", elem_classes="vg-secondary")
                    attempt = audio_input("Your attempt", upload=UPLOADS)
                    with gr.Accordion("Test mode", open=False):
                        attempt_type = gr.Radio(ATTEMPT_TYPES, value="Genuine", label="Label this attempt",
                                                info="Saved with the scores in experiments/login_log.csv")
                    login_btn = gr.Button("Verify my voice", variant="primary", size="lg")
                with gr.Column(scale=1, min_width=320):
                    gr.HTML("<div class='vg-section-title'>Result</div>")
                    result = gr.HTML("<div class='vg-placeholder'>Say the phrase, then press "
                                     "<b>Verify my voice</b>. Every check's score appears here.</div>")

    enroll_btn.click(do_enroll, [name, clip1, clip2, clip3], [enroll_out, users_box, user])
    new_btn.click(new_challenge, None, [token_state, challenge])
    login_btn.click(do_login, [user, attempt, token_state, attempt_type],
                    [result, token_state, challenge, attempt])
    if config.TWO_STAGE_CHALLENGE:
        attempt.start_recording(reveal_second, token_state, challenge, show_progress="hidden")
    demo.load(new_challenge, None, [token_state, challenge], show_progress="hidden").then(
        lambda: (users_dropdown(), users_html()), None, [user, users_box], show_progress="hidden")


if __name__ == "__main__":
    print("Loading models (the first run downloads about 1.5 GB)...")
    verify.warm_up()
    detect.warm_up()
    liveness.warm_up()
    replay.warm_up()
    demo.launch(server_name="127.0.0.1", server_port=7860)

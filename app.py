"""VoiceGate: deepfake-resistant voice login prototype.

Run from the repo root:
    .venv\\Scripts\\python app.py
then open http://127.0.0.1:7860

Login = liveness (random phrase) + spoof detection (AASIST)
        + speaker verification (ECAPA-TDNN). Access only if every active check passes.
"""
import csv
import html
import shutil
from datetime import datetime
from pathlib import Path

import gradio as gr

from pipeline import detect, liveness, verify
from pipeline.config import LOG_FILE, SAMPLE_RATE, SPOOF_THRESHOLD, VERIFY_THRESHOLD
from pipeline.enroll import clean_name, enroll, enrolled_users, load_voiceprint
from pipeline.liveness import check_phrase, random_phrase
from preprocessing.preprocess import preprocess

GREEN, GREEN_2, GOLD = "#154734", "#1d5a40", "#FFB81C"
ATTEMPT_TYPES = ["Genuine", "Impostor", "L1 Replay", "L2 AI clone"]
MIN_SECONDS = 1.5

# Every login attempt's audio is kept locally (gitignored: biometric data) so thresholds
# can be calibrated on real app recordings:
#   .venv\Scripts\python scripts/calibrate_detection.py experiments/audio/real experiments/audio/attacks
ATTEMPT_AUDIO_DIR = LOG_FILE.parent / "audio"
AUDIO_FOLDER = {
    "Genuine": "real/{user}",
    "Impostor": "real/impostor",
    "L1 Replay": "attacks/l1_replay",
    "L2 AI clone": "attacks/l2_clone",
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


def phrase_html(phrase: str) -> str:
    return (
        "<div class='vg-challenge'><div class='vg-kicker'>Say this phrase</div>"
        f"<div class='vg-phrase'>“{html.escape(phrase)}”</div>"
        "<div class='vg-hint'>Press record, wait one second, then read it out loud. A new phrase is issued after every attempt, so old recordings can't be reused.</div></div>"
    )


def notice(kind: str, title: str, body: str = "") -> str:
    return f"<div class='vg-notice {kind}'><b>{html.escape(title)}</b>{'<br>' + body if body else ''}</div>"


def bar(score: float, lo: float, hi: float, threshold: float, ok: bool) -> str:
    pos = lambda v: max(0.0, min(100.0, (v - lo) / (hi - lo) * 100))
    return (
        f"<div class='vg-bar'><div class='vg-fill {'ok' if ok else 'bad'}' style='width:{pos(score):.1f}%'></div>"
        f"<div class='vg-mark' style='left:{pos(threshold):.1f}%' title='threshold'></div></div>"
    )


def check_card(title: str, status: str, value: str, detail: str, meter: str = "") -> str:
    label = {"pass": "Passed", "fail": "Failed", "pending": "Pending"}[status]
    return (
        f"<div class='vg-card'><div class='vg-card-top'><span class='vg-card-title'>{title}</span>"
        f"<span class='vg-pill {status}'>{label}</span></div>"
        f"<div class='vg-score'>{value}</div>{meter}<div class='vg-detail'>{detail}</div></div>"
    )


def log_attempt(row: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    new = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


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


def new_challenge():
    p = random_phrase()
    return p, phrase_html(p)


def do_login(user, audio, phrase, attempt_type):
    fresh, fresh_html = new_challenge()
    if not user:
        return notice("warn", "Pick an enrolled user first."), phrase, phrase_html(phrase), audio
    if not audio:
        return notice("warn", "Record or upload your attempt first."), phrase, phrase_html(phrase), audio
    try:
        wav = load_clip(audio)
    except Exception as e:
        return notice("bad", "Couldn't read the recording.", html.escape(str(e))), phrase, phrase_html(phrase), audio

    # 1. Liveness
    try:
        live_ok, transcript = check_phrase(audio, phrase)
        live_status = "pass" if live_ok else "fail"
        live_card = check_card(
            "Liveness", live_status, "Match" if live_ok else "No match",
            f"Heard: “{html.escape(transcript)}”",
        )
    except NotImplementedError:
        live_ok, live_status, transcript = None, "pending", ""
        live_card = check_card("Liveness", "pending", "Not active", "Whisper phrase check is still in progress.")

    # 2. Spoof detection
    s = detect.spoof_score(audio)  # the original file: AASIST needs the silence that load_clip trims
    spoof_ok = s >= SPOOF_THRESHOLD
    spoof_card = check_card(
        "Deepfake detection", "pass" if spoof_ok else "fail", f"{s:+.2f}",
        f"AASIST bona fide score · threshold {SPOOF_THRESHOLD:+.2f}",
        bar(s, -10, 10, SPOOF_THRESHOLD, spoof_ok),
    )

    # 3. Speaker verification
    v = verify.similarity(verify.embed(wav), load_voiceprint(user))
    verify_ok = v >= VERIFY_THRESHOLD
    verify_card = check_card(
        "Speaker match", "pass" if verify_ok else "fail", f"{v:.2f}",
        f"ECAPA-TDNN similarity to {html.escape(user)} · threshold {VERIFY_THRESHOLD:.2f}",
        bar(v, 0, 1, VERIFY_THRESHOLD, verify_ok),
    )

    reasons = []
    if live_ok is False:
        reasons.append("the phrase didn't match the challenge")
    if not spoof_ok:
        reasons.append("the audio looks synthetic or replayed")
    if not verify_ok:
        reasons.append(f"the voice doesn't match {user}")
    granted = not reasons
    sub = (
        f"Verified as <b>{html.escape(user)}</b>." if granted
        else "Rejected because " + "; ".join(reasons) + "."
    )
    if live_ok is None:
        sub += " <span class='vg-muted'>(Liveness not yet active.)</span>"
    decision = (
        f"<div class='vg-decision {'accept' if granted else 'reject'}'>"
        f"<div class='vg-decision-title'>{'Access granted' if granted else 'Access denied'}</div>"
        f"<div class='vg-decision-sub'>{sub}</div></div>"
    )

    stamp = datetime.now().isoformat(timespec="seconds")
    save_attempt_audio(audio, user, attempt_type, stamp)
    log_attempt({
        "time": stamp,
        "claimed_user": user,
        "attempt_type": attempt_type,
        "phrase": phrase,
        "transcript": transcript,
        "liveness": live_status,
        "spoof_score": round(s, 4),
        "verify_score": round(v, 4),
        "decision": "ACCEPT" if granted else "REJECT",
    })
    result = decision + f"<div class='vg-checks'>{live_card}{spoof_card}{verify_card}</div>"
    return result, fresh, fresh_html, None


# ---------------------------------------------------------------- styling
green = gr.themes.Color(
    c50="#eef5f1", c100="#d6e7dd", c200="#aecfbb", c300="#7fb294", c400="#4f9170", c500="#2a6e4f",
    c600="#1d5a40", c700="#154734", c800="#10382a", c900="#0b2a1f", c950="#071c14", name="baylor_green",
)
theme = gr.themes.Base(
    primary_hue=green, neutral_hue=gr.themes.colors.gray,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#f5f7f6",
    block_background_fill="#ffffff",
    block_border_color="#e1e8e4",
    block_shadow="0 1px 2px rgba(16,56,42,0.04)",
    block_label_text_color="#3d5247",
    block_title_text_color="#13241c",
    button_primary_background_fill=GREEN,
    button_primary_background_fill_hover=GREEN_2,
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#eef5f1",
    button_secondary_text_color=GREEN,
    button_secondary_border_color=GREEN,
    input_border_color_focus=GREEN,
    color_accent=GREEN,
    color_accent_soft="#eef5f1",
)

CSS = f"""
:root {{ --g:{GREEN}; --g2:{GREEN_2}; --gold:{GOLD}; --ink:#13241c; --muted:#5b6b63; --line:#e1e8e4; }}
.gradio-container {{ max-width: 1120px !important; margin: 0 auto !important; }}
footer {{ display: none !important; }}

.vg-header {{ background: var(--g); border-radius: 18px; padding: 26px 30px; display: flex;
  align-items: center; gap: 18px; border-bottom: 4px solid var(--gold); }}
.vg-logo {{ width: 52px; height: 52px; border-radius: 14px; background: rgba(255,255,255,0.1);
  display: grid; place-items: center; flex-shrink: 0; }}
.vg-header h1 {{ color: #fff !important; font-size: 26px !important; font-weight: 700 !important;
  margin: 0 !important; letter-spacing: -0.01em; }}
.vg-header p {{ color: rgba(255,255,255,0.78) !important; margin: 4px 0 0 !important; font-size: 14px; }}
.vg-badge {{ margin-left: auto; background: var(--gold); color: var(--g); font-weight: 700;
  font-size: 11px; letter-spacing: 0.08em; padding: 6px 10px; border-radius: 999px; }}

.vg-tabs button[role="tab"] {{ font-weight: 600 !important; font-size: 15px !important; }}
.vg-tabs button[role="tab"][aria-selected="true"], .vg-tabs button.selected {{
  color: var(--g) !important; border-color: var(--gold) !important; }}

.vg-section-title {{ font-size: 13px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--g); margin: 4px 0 2px; }}
.vg-help {{ color: var(--muted); font-size: 14px; line-height: 1.5; margin: 0; }}

.vg-challenge {{ background: #fff; border: 1px solid var(--line); border-left: 5px solid var(--gold);
  border-radius: 14px; padding: 18px 20px; }}
.vg-kicker {{ font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }}
.vg-phrase {{ font-size: 28px; font-weight: 700; color: var(--g); margin: 6px 0 4px; letter-spacing: -0.01em; }}
.vg-hint {{ font-size: 13px; color: var(--muted); }}

.vg-chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.vg-chip {{ background: #eef5f1; color: var(--g); border: 1px solid #d6e7dd; border-radius: 999px;
  padding: 5px 12px; font-size: 14px; font-weight: 600; }}
.vg-empty, .vg-placeholder {{ color: var(--muted); font-size: 14px; }}
.vg-placeholder {{ border: 1.5px dashed #cfdad4; border-radius: 14px; padding: 36px 20px; text-align: center; background: #fbfcfb; }}

.vg-notice {{ border-radius: 12px; padding: 14px 16px; font-size: 14px; line-height: 1.5; border: 1px solid; }}
.vg-notice.good {{ background: #eef5f1; border-color: #aecfbb; color: var(--g); }}
.vg-notice.warn {{ background: #fff7e0; border-color: #f5d48a; color: #6b4a00; }}
.vg-notice.bad  {{ background: #fdeeee; border-color: #f1b8b4; color: #8a1c12; }}

.vg-decision {{ border-radius: 14px; padding: 18px 20px; margin-bottom: 14px; }}
.vg-decision.accept {{ background: var(--g); border-bottom: 4px solid var(--gold); }}
.vg-decision.accept, .vg-decision.accept * {{ color: #fff !important; }}
.vg-decision.reject {{ background: #fdeeee; border: 1px solid #f1b8b4; }}
.vg-decision.reject, .vg-decision.reject * {{ color: #8a1c12 !important; }}
.vg-secondary {{ border: 1.5px solid var(--g) !important; color: var(--g) !important; background: #fff !important; }}
.vg-secondary:hover {{ background: #eef5f1 !important; }}
.vg-decision-title {{ font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
.vg-decision-sub {{ font-size: 14px; margin-top: 4px; opacity: 0.92; }}
.vg-muted {{ opacity: 0.75; }}

.vg-checks {{ display: grid; grid-template-columns: 1fr; gap: 10px; }}
.vg-card {{ background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px; }}
.vg-card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.vg-card-title {{ font-size: 13px; font-weight: 700; color: var(--ink); }}
.vg-pill {{ font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; letter-spacing: 0.03em; }}
.vg-pill.pass {{ background: #e3f1e8; color: var(--g); }}
.vg-pill.fail {{ background: #fdeeee; color: #8a1c12; }}
.vg-pill.pending {{ background: #fff4d6; color: #7a5300; }}
.vg-score {{ font-size: 26px; font-weight: 700; color: var(--ink); margin: 8px 0 8px; font-variant-numeric: tabular-nums; }}
.vg-detail {{ font-size: 12px; color: var(--muted); margin-top: 8px; line-height: 1.4; }}
.vg-bar {{ position: relative; height: 8px; background: #e8eeea; border-radius: 999px; }}
.vg-fill {{ height: 100%; border-radius: 999px; }}
.vg-fill.ok {{ background: var(--g); }}
.vg-fill.bad {{ background: #c4473c; }}
.vg-mark {{ position: absolute; top: -4px; width: 3px; height: 16px; background: var(--gold); border-radius: 2px; transform: translateX(-1px); }}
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
# Those filters reshape the voice and leave processing artifacts that AASIST can read as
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

LOGO = f"""<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="{GOLD}" stroke-width="2.2"
 stroke-linecap="round"><path d="M3 10v4M7 7v10M11 4v16M15 8v8M19 11v2"/></svg>"""

HEADER = f"""
<div class="vg-header">
  <div class="vg-logo">{LOGO}</div>
  <div><h1>VoiceGate</h1><p>Deepfake-resistant voice login · liveness + spoof detection + speaker verification</p></div>
  <div class="vg-badge">PROTOTYPE</div>
</div>
"""

WAVE = gr.WaveformOptions(waveform_color="#aecfbb", waveform_progress_color=GREEN)


def audio_input(label: str) -> gr.Audio:
    return gr.Audio(sources=["microphone", "upload"], type="filepath", label=label,
                    waveform_options=WAVE, show_download_button=False)


# ---------------------------------------------------------------- layout
with gr.Blocks(theme=theme, css=CSS, js=FORCE_LIGHT, head=RAW_MIC, title="VoiceGate") as demo:
    gr.HTML(HEADER)
    phrase_state = gr.State("")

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
                    attempt = audio_input("Your attempt")
                    with gr.Accordion("Test mode", open=False):
                        attempt_type = gr.Radio(ATTEMPT_TYPES, value="Genuine", label="Label this attempt",
                                                info="Saved with the scores in experiments/login_log.csv")
                    login_btn = gr.Button("Verify my voice", variant="primary", size="lg")
                with gr.Column(scale=1, min_width=320):
                    gr.HTML("<div class='vg-section-title'>Result</div>")
                    result = gr.HTML("<div class='vg-placeholder'>Say the phrase, then press "
                                     "<b>Verify my voice</b>. Every check's score appears here.</div>")

    enroll_btn.click(do_enroll, [name, clip1, clip2, clip3], [enroll_out, users_box, user])
    new_btn.click(new_challenge, None, [phrase_state, challenge])
    login_btn.click(do_login, [user, attempt, phrase_state, attempt_type],
                    [result, phrase_state, challenge, attempt])
    demo.load(new_challenge, None, [phrase_state, challenge], show_progress="hidden").then(
        lambda: (users_dropdown(), users_html()), None, [user, users_box], show_progress="hidden")


if __name__ == "__main__":
    print("Loading models (first run downloads ECAPA-TDNN and Whisper)...")
    verify.warm_up()
    detect.warm_up()
    liveness.warm_up()
    demo.launch(server_name="127.0.0.1", server_port=7860)

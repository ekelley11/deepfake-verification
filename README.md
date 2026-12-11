# VoiceGate: Deepfake-Resistant Voice Verification

A voice login web app. Every login attempt must pass three checks:

1. **Liveness:** did the person say the random sentence shown on screen? (Whisper)
2. **Deepfake / spoof detection:** is this real human speech, not AI-generated? (AASIST)
3. **Speaker verification:** is this the enrolled person? (ECAPA-TDNN via SpeechBrain)

Access is granted only if all three pass, and the app shows every score and threshold.

## Repository layout

```
app.py           The web app (Gradio): Enroll and Log in tabs
pipeline/        The checks: enroll.py, verify.py, detect.py, liveness.py, config.py (thresholds)
scripts/         calibrate.py, calibrate_detection.py (pick thresholds), analyze_results.py (attack evaluation)
experiments/     login_log.csv (scores of every attempt), results.md, score_chart.png
preprocessing/   Audio preprocessing: mono, 16 kHz resample, silence trim, normalize
verification/    Stand-alone ECAPA-TDNN inference test
detection/       Stand-alone AASIST inference test (+ the cloned AASIST repo, not committed)
docs/            Consent form template
data/            Local audio only, never committed
```

**No raw biometric data is in this repository.** Recordings, voiceprints (`enrollments/`)
and saved login audio (`experiments/audio/`) are gitignored and stay on the demo laptop.

## Setup (Windows, Python 3.11)

Run these in a terminal opened in the repo folder:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Always run scripts with `.venv\Scripts\python` (as below). Plain `pip`/`python` can
silently use your system Python instead of the project environment.

Then fetch the AASIST code and pretrained weights (one time):

```bash
git clone https://github.com/clovaai/aasist.git detection/aasist
```

## Run the app (VoiceGate prototype)

```bash
.venv\Scripts\python app.py
```

Then open http://127.0.0.1:7860 (first start takes about a minute while the models load).

1. **Enroll:** type a name, record 3 clips of 5–8 seconds each (read a full sentence), press
   *Create voiceprint*. Use the same laptop mic you will log in with.
2. **Log in:** pick the name, press record, wait one second, read the sentence on screen,
   press *Verify my voice*. The result shows each check's score against its threshold.
3. **Test mode** (under the login button): label an attempt as Genuine, Impostor, L1 Replay
   or L2 AI clone. Every attempt's scores go to `experiments/login_log.csv` and its audio to
   `experiments/audio/` (local only).

The app records the raw microphone signal: it turns off the browser's noise suppression,
echo cancellation and auto-gain, because those filters leave artifacts the deepfake detector
can mistake for synthetic speech.

### Calibrate thresholds and evaluate attacks

```bash
.venv\Scripts\python scripts/calibrate_detection.py experiments/audio/real experiments/audio/attacks
.venv\Scripts\python scripts/analyze_results.py
```

The first suggests `SPOOF_THRESHOLD` from real vs. attack recordings made through the app.
The second re-scores the whole log with the thresholds in `pipeline/config.py` and writes
`experiments/results.md` and `experiments/score_chart.png`. Restart the app after changing
`pipeline/config.py`.

## How the checks work

| Check | Model | Input | How it decides | Trained on |
|---|---|---|---|---|
| Liveness | Whisper `base.en` (encoder-decoder transformer) | 16 kHz audio | Transcribes the attempt; passes if at least 75% of the challenge sentence's words match. A recording made earlier says the wrong sentence. | 680,000 hours of web audio |
| Deepfake detection | AASIST | ~4 s of raw 16 kHz waveform | A learnable filter bank feeds graph attention over frequency bands (spectral cues) and over time segments (temporal cues), which are then combined. Scores how likely the audio is real speech. | ASVspoof 2019 LA: real speech and 19 text-to-speech / voice-conversion systems |
| Speaker verification | ECAPA-TDNN | 16 kHz audio, silence trimmed | Turns speech into a 192-number voiceprint; compares it with the enrolled voiceprint (average of 3 clips) by cosine similarity. | VoxCeleb 1 + 2: about 7,000 celebrities |

## Chosen thresholds (`pipeline/config.py`)

Tuned to **minimize false accepts** (impostors and fakes getting in), from
`experiments/login_log.csv` and the recordings saved on Dec 11.

| Threshold | Value | Why |
|---|---|---|
| `VERIFY_THRESHOLD` | 0.45 | We scored 27 live clips against all four voiceprints. The right person scored 0.46–0.83 and the wrong person at most 0.448, so 0.45 separates them, with a thin margin. Earlier values were too low: 0.20 let an AI clone in, and at 0.30 one member could pass this check as another. |
| `SPOOF_THRESHOLD` | −2.5 | Provisional, and too strict: it rejects 12 of 27 live clips and catches 1 of 4 replays. To be re-set once AI clones are recorded through the app. |
| `LIVENESS_THRESHOLD` | 0.85 | At most one wrong word in nine. |

## Attack evaluation

Full numbers: [`experiments/results.md`](experiments/results.md) · chart:
[`experiments/score_chart.png`](experiments/score_chart.png) (regenerate with
`scripts/analyze_results.py`).

![Scores of every login attempt against the thresholds](experiments/score_chart.png)

**What was detected**
- **Impostors** (another member's real voice): 10 of 10 raw-mic attempts are rejected, all by
  speaker verification.
- **An AI clone saying the wrong sentence** was rejected by liveness.

**What got through, and why**
- **Deepfake detection does not separate real from fake on our laptop mic.** Live speech scores
  −5.6 to +1.3, and replays land in the same range (−4.9 to +0.1). AASIST was trained on clean
  studio recordings (ASVspoof 2019), so a laptop mic and room shift every score. On our small
  sample of the benchmark itself, the same model ranks every real clip (+4.9 to +5.8) above
  every fake (−9.7 to −0.04).
- **AASIST never saw replay attacks** during training (the ASVspoof 2019 LA set has none), so a
  replayed recording of a real voice can look real to it.
- **A replay or clone of the *current* sentence beats liveness**, because the words are right.
  Liveness only stops recordings made before the sentence was shown. 3 of 4 raw-mic replays of
  the current sentence get in.
- **One AI clone got in on Dec 6** with a speaker score of 0.24, when the threshold was 0.20.
  Today's 0.45 rejects it.

**Limits of this evaluation**
- Few attempts per attack, all on one laptop, and the thresholds were chosen on the same data
  they are reported on.
- No AI clones have been recorded through the raw-mic path yet.
- Six logins first marked Genuine were relabeled Impostor after their audio matched a different
  member's voiceprint. The Dec 6 audio was not saved, so labels from that day can't be checked.

**Next steps:** test AI clones through the app and re-set `SPOOF_THRESHOLD`; fine-tune or
replace AASIST with a detector trained on more varied audio (e.g. ASVspoof 2021 / In-the-Wild).

## Inference tests

```bash
.venv\Scripts\python verification/test_verification.py data/samples/a.wav data/samples/b.wav
.venv\Scripts\python detection/test_detection.py data/samples/a.wav
.venv\Scripts\python preprocessing/preprocess.py data/raw data/processed
```

## Models

| Role | Model | Citation |
|---|---|---|
| Speaker verification | ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`) | Desplanques, Thienpondt, Demuynck. *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification.* Interspeech 2020. |
| Toolkit | SpeechBrain | Ravanelli et al. *SpeechBrain: A General-Purpose Speech Toolkit.* arXiv:2106.04624, 2021. |
| Spoof detection | AASIST (pretrained on ASVspoof 2019 LA) | Jung et al. *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks.* ICASSP 2022. |
| Liveness (speech to text) | Whisper (`base.en`) | Radford, Kim, Xu, Brockman, McLeavey, Sutskever. *Robust Speech Recognition via Large-Scale Weak Supervision.* ICML 2023. |
| Benchmark data | ASVspoof 2019 Logical Access | Wang et al. *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech.* Computer Speech & Language, 2020. |

## Labor division

| Member | Role | Owns |
|---|---|---|
| Elijah Kelley | PM / Integration | Repo, environment, README, final PDF |
| Lukas John | Verification | `verification/`, ECAPA-TDNN test + screenshot, citations |
| Wellborn Fuller| Detection | `detection/`, AASIST test + screenshot, model explanation |
| Roy Cannedy | Data & Preprocessing | `preprocessing/`, consent forms, enrollment recordings, benchmark samples |

## Data & consent

- Recordings are collected only after a signed consent form (`docs/consent_form_template.md`);
  the cloning volunteer also consented to an AI copy of their voice for attack testing.
- Signed forms and all audio stay **out of this repo** (shared privately, e.g. Google Drive).
- Benchmark fakes come from the public ASVspoof 2019 LA dataset (small subset only).
